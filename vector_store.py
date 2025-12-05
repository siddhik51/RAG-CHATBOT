import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL='all-MiniLM-L6-v2'

def load_vector_store():

    index=faiss.read_index('faiss_index.bin')

    with open('chunks.pkl','rb') as f:
        chunks=pickle.load(f)

    model=SentenceTransformer(EMBEDDING_MODEL)

    return index,chunks,model

def search_faiss(query,index,model,chunks,k=3):

    query_embedding=model.encode([query]).astype('float32')
    D,I=index.search(query_embedding,k)

    
    results=[chunks[i] for i in I[0]]


    return results