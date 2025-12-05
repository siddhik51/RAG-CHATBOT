from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle
import faiss

model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("faiss_index.bin")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/chat")
def chat(request: Query):
    query_text = request.question

    query_embedding = model.encode([query_text]).astype("float32")

    D, I = index.search(query_embedding, k=3)

    retrieved_chunks = "\n".join([chunks[idx] for idx in I[0]])

    answer = f"""
You asked: {query_text}

Here is the most relevant information:

{retrieved_chunks}
"""

    return {"answer": answer.strip()}
