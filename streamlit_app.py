import io
import os
import re
import uuid
from typing import List, Tuple

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import ollama
import streamlit as st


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


def get_collection():
    chroma = chromadb.PersistentClient(path="./db")
    collection_name = os.getenv("COLLECTION_NAME", "docs_ollama")
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    require_ollama_model(embedding_model)
    embedding_fn = OllamaEmbeddingFunction(model_name=embedding_model)
    return chroma.get_or_create_collection(
        collection_name,
        embedding_function=embedding_fn,
    )


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(cleaned[start:end])
        start = end - overlap if end - overlap > 0 else end
    return chunks


def extract_text(filename: str, data: bytes) -> Tuple[str, str]:
    lower = filename.lower()
    if lower.endswith(".txt"):
        try:
            return data.decode("utf-8"), "text/plain"
        except UnicodeDecodeError:
            return data.decode("latin-1"), "text/plain"

    if lower.endswith(".pdf"):
        try:
            import PyPDF2
        except Exception:
            return "", "pdf-missing"
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        text = []
        for page in reader.pages:
            text.append(page.extract_text() or "")
        return "\n".join(text), "application/pdf"

    if lower.endswith(".docx"):
        try:
            import docx
        except Exception:
            return "", "docx-missing"
        doc = docx.Document(io.BytesIO(data))
        text = [p.text for p in doc.paragraphs]
        return "\n".join(text), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    return "", "unsupported"


def index_document(filename: str, text: str) -> int:
    collection = get_collection()
    chunks = chunk_text(text)
    if not chunks:
        return 0
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return len(chunks)


def answer_question(question: str, top_k: int = 3) -> str:
    collection = get_collection()
    results = collection.query(query_texts=[question], n_results=top_k)
    docs = results.get("documents", [[]])[0]
    context = "\n\n".join(docs) if docs else ""
    llm_model = os.getenv("LLM_MODEL", "tinyllama")
    require_ollama_model(llm_model)
    response = ollama.generate(
        model=llm_model,
        prompt=(
            "Use the context below to answer the question. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer clearly and concisely:"
        ),
    )
    return response.get("response", "")


st.set_page_config(page_title="RAG FastAPI + Streamlit", layout="wide")
st.title("RAG App (Streamlit UI)")

st.header("Upload document")
uploaded = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])
if uploaded:
    data = uploaded.read()
    text, kind = extract_text(uploaded.name, data)
    if kind in {"pdf-missing", "docx-missing"}:
        st.error("Required parser not installed for this file type.")
    elif kind == "unsupported":
        st.error("Unsupported file type.")
    else:
        try:
            count = index_document(uploaded.name, text)
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            st.success(f"Stored {count} chunks from {uploaded.name}")

st.header("Ask a question")
question = st.text_input("Question")
if st.button("Ask") and question.strip():
    with st.spinner("Generating answer..."):
        try:
            answer = answer_question(question.strip())
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            st.write(answer)
