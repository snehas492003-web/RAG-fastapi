from fastapi import FastAPI
import os

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import ollama

app = FastAPI()
chroma = chromadb.PersistentClient(path="./db")
collection_name = os.getenv("COLLECTION_NAME", "docs_ollama")
embedding_model = os.getenv("EMBEDDING_MODEL", "chroma/all-minilm-l6-v2-f32")
embedding_fn = OllamaEmbeddingFunction(model_name=embedding_model)
collection = chroma.get_or_create_collection(
    collection_name,
    embedding_function=embedding_fn,
)

@app.post("/query")
def query(q: str):
    results = collection.query(query_texts=[q], n_results=3)
    if results.get("documents") and results["documents"][0]:
        context = "\n\n".join(results["documents"][0])
    else:
        context = ""

    answer = ollama.generate(
        model=os.getenv("LLM_MODEL", "tinyllama"),
        prompt=(
            "Use the context below to answer the question. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {q}\n\nAnswer clearly and concisely:"
        ),
    )

    return {"answer": answer["response"]}