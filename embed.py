import os

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import ollama

def require_ollama_model(model_name: str) -> None:
    try:
        ollama.show(model_name)
    except Exception as exc:
        message = str(exc).lower()
        if "connection" in message or "connect" in message:
            raise RuntimeError("Ollama server not reachable. Start with `ollama serve`.") from exc
        raise RuntimeError(
            f'Ollama model "{model_name}" not found. Run: `ollama pull {model_name}`.'
        ) from exc


client = chromadb.PersistentClient(path="./db")
collection_name = os.getenv("COLLECTION_NAME", "docs_ollama")
embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
require_ollama_model(embedding_model)
embedding_fn = OllamaEmbeddingFunction(model_name=embedding_model)
collections = client.get_or_create_collection(
    collection_name,
    embedding_function=embedding_fn,
)

with open("k8k.txt","r") as f:
    text = f.read()
    collections.add(documents=[text],ids=["k8k"])

print("Embedding stored in chromadb")