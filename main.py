from fastapi import FastAPI, Query, HTTPException
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from dotenv import load_dotenv
import dspy
import pickle


# Environment Configuration
load_dotenv()

CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
CAMPUSAI_API_URL = "https://campusai.compute.dtu.dk/api"
CAMPUSAI_MODEL = "Gemma3"

# Configure DSPy with the local CampusAI LLM
model = "openai/" + CAMPUSAI_MODEL # Note the ‘openai/‘ prefix!
lm = dspy.LM(model, api_key=CAMPUSAI_API_KEY, api_base=CAMPUSAI_API_URL)
dspy.configure(lm=lm)


# Initialize FastAPI App
app = FastAPI()


# DSPy Signature
class CourseAnswer(dspy.Signature):
    query = dspy.InputField()
    context = dspy.InputField()
    answer = dspy.OutputField()

answer_predictor = dspy.Predict(CourseAnswer)



# Load data
# keep only relevant fields

data = []
with open("dtu_courses.jsonl", "r") as f:
    for line in f:
        course = json.loads(line)
        fields = course.get("fields", {})
        filtered = {
            "course_code": course.get("course_code"),
            "title": course.get("title"),
            "Point( ECTS )": fields.get("Point( ECTS )"),
            "Responsible": fields.get("Responsible"),
            "Course co-responsible": fields.get("Course co-responsible"),
            "learning_objectives": course.get("learning_objectives"),
        }
        data.append(filtered)

print(len(data), "courses loaded.")



# Prepare corpus as a list of courses
# each course is a string with its title + ects + responsible + co-responsible + learning objectives
# course id is removed from title

courses_ids=list([course["course_code"] for course in data])
courses_corpus=[]
for course in data:
    title=course["title"]
    title_clean=re.sub(r"\d+", "", title).strip()
    ects=str(course["Point( ECTS )"])

    resp=course["Responsible"]
    if type(resp) == list:
        resp_clean=", ".join([person.split(",", 1)[0].strip() for person in resp])
    else:
        resp_clean=resp.split(",", 1)[0].strip()

    co_resp=course["Course co-responsible"]
    if type(co_resp) == list:
        co_resp_clean=", ".join([person.split(",", 1)[0].strip() for person in co_resp])
    elif type(co_resp) == str:
        co_resp_clean=co_resp.split(",", 1)[0].strip()
    else:
        co_resp_clean=""

    lobj=course["learning_objectives"]
    text = "\n".join([
        title_clean,
        ects,
        resp_clean,
        co_resp_clean,
        "\n".join(lobj)
    ])
    courses_corpus.append(text)

no_courses=len(courses_ids)
print(no_courses, "courses in corpus")



# Dense embeddings
# normalize embeddings for easy cosine similarity computation

dense_path = "courses_dense_embeddings.npy"
sentence_model = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2")

if os.path.exists(dense_path):
    print("Loading precomputed dense embeddings...")
    embed_courses = np.load(dense_path)
else:
    print("Computing dense embeddings...")
    embed_courses = sentence_model.encode(courses_corpus, normalize_embeddings=True)
    np.save(dense_path, embed_courses)
    print("Dense embeddings saved to", dense_path)

print("Dense embeddings ready.")
print("Dense embeddings dimensions for courses:", embed_courses.shape)


# TF IDF sparse matrix
# lowercase (default), remove stopwords and allow bigrams

tfidf_courses=TfidfVectorizer(stop_words='english',ngram_range=(1, 2))  
sparse_courses=tfidf_courses.fit_transform(courses_corpus)

print("Sparse matrix computed.")
print("Sparse matrix dimensions for courses:", sparse_courses.shape)



# Retrieval Function
def topk_courses(query, topk, mode, alpha=0.2):

    """
    Returns the top_k courses most similar to the given query.
    Choose between a sparse (TF-IDF), dense (embedding) or hybrid ( alpha*dense + (1 - alpha)*sparse ) retriever.
    Compare the embeddings of title + learning objectives between the given query and all the possible courses.
    """

    query = query.strip().lower()
    query_sparse = tfidf_courses.transform([query])
    sim_sparse = cosine_similarity(query_sparse, sparse_courses).flatten()
    query_embeddings = sentence_model.encode(query, normalize_embeddings=True)
    sim_dense = query_embeddings @ embed_courses.T

    if mode == "sparse":
        sim = sim_sparse
    elif mode == "dense":
        sim = sim_dense
    else: 
        sim_sparse = (sim_sparse - np.min(sim_sparse)) / (np.ptp(sim_sparse) + 1e-8)
        sim_dense = (sim_dense - np.min(sim_dense)) / (np.ptp(sim_dense) + 1e-8)
        sim = (alpha * sim_dense) + ((1 - alpha) * sim_sparse)
    
    top_k_idx = np.argsort(-sim)[:topk]

    results = [
        {"course_code": courses_ids[i], "title": data[i]["title"], "score": float(sim[i])}
        for i in top_k_idx
    ]

    return results



# Search endpoint

@app.get("/v1/search")
def retrieve_courses(
        query: str = Query("machine learning"),
        topk: int = Query(10),
        mode: str = Query("dense"),
        alpha: float = Query(0.2)
    ):

    """Retrieve top-k relevant courses using sparse or dense retrieval."""

    if topk > no_courses:
        raise HTTPException(status_code=400,detail=f"topk must be smaller or equal to {no_courses}")
    if mode not in ["sparse", "dense","hybrid"]:
        raise HTTPException(status_code=400, detail="mode must be 'sparse', 'dense' or 'hybrid'")

    results=topk_courses(query, topk, mode, alpha)

    return {"query": query,
            "mode": mode,
            "results": results}



# Question answering endpoint 

@app.get("/v1/ask")
def generate_answer(query: str = Query(),
                    topk: int = Query(),
                    mode: str = Query(),
                    alpha: float = Query(0.2)):
    
    """Answer user questions about DTU courses using RAG."""
    
    if topk > no_courses:
        raise HTTPException(status_code=400,detail=f"topk must be smaller or equal to {no_courses}")
    if mode not in ["sparse", "dense", "hybrid"]:
        raise HTTPException(status_code=400, detail="mode must be 'sparse', 'dense' or 'hybrid'")

    # retrieve relevant courses
    top_courses=topk_courses(query, topk, mode, alpha)

    # build context from relevant courses with max length
    context_snippets = []
    total_length = 0
    max_prompt_length = 4000
    for course in top_courses:
        idx = courses_ids.index(course["course_code"])
        course_data = data[idx]

        snippet = (
            f"Course: {course_data['title']}\n"
            f"ECTS: {course_data['Point( ECTS )']}\n"
            f"Responsible: {course_data['Responsible']}\n"
            f"Co-responsible: {course_data['Course co-responsible']}\n"
            f"Objectives: {'; '.join(course_data.get('learning_objectives', []))}"
        )

        if total_length + len(snippet) < max_prompt_length:
            context_snippets.append(snippet)
            total_length += len(snippet)
        else:
            break
        
    context_text = "\n\n".join(context_snippets)

    # generate the answer
    prediction = answer_predictor(query=query, context=context_text)

    retrieved_courses = [
        {"course_code": c["course_code"], "title": c["title"]}
        for c in top_courses
    ]

    return {
        "query": query,
        "answer": prediction.answer,
        "retrieved_courses": retrieved_courses
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)