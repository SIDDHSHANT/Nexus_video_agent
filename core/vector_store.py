import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

CHROMA_DIR = str(BASE_DIR / "vector_db")
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_embeddings = None


def _get_device() -> str:
    import torch

    if torch.cuda.is_available() and os.getenv("USE_GPU", "true").lower() == "true":
        return "cuda"
    return "cpu"


def get_embeddings():
    """Return a cached HuggingFaceEmbeddings instance, preferring local cache first."""
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    from langchain_huggingface import HuggingFaceEmbeddings

    device = _get_device()
    try:
        # Try local cache first to avoid slow/failing HuggingFace Hub HEAD checks
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device, "local_files_only": True},
        )
    except Exception:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
        )
    return _embeddings


def build_vector_store(transcript: str, persist: bool = False):
    """Build an isolated Chroma vector store for the given transcript."""
    import chromadb
    from langchain_chroma import Chroma

    print("Building vector store...")
    text = (transcript or "").strip()
    if not text:
        raise ValueError("Cannot build search index from an empty transcript.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
    )
    chunks = splitter.split_text(text) or [text]

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    if persist:
        return Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
        )

    # Use an isolated ephemeral client per video so multiple runs never mix videos or lock SQLite files
    client = chromadb.EphemeralClient()
    collection_name = f"study_{uuid.uuid4().hex[:10]}"
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        client=client,
        collection_name=collection_name,
    )


def load_vector_store():
    """Load a persisted Chroma vector store from disk."""
    from langchain_chroma import Chroma

    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def get_retriever(vector_store, k: int = 4):
    """Create a similarity retriever from a Chroma vector store."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
