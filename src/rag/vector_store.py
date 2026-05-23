"""
src/rag/vector_store.py
────────────────────────
Sets up ChromaDB as the vector store and provides retriever functionality.

WHAT IS CHROMADB?
ChromaDB is an open-source, local vector database. It:
- Stores document chunks as embeddings (vectors)
- Efficiently finds the most semantically similar chunks given a query vector
- Persists data to disk between runs

RETRIEVAL FLOW:
  Query → Embed query → Search ChromaDB → Return top-K chunks → Feed to LLM
"""

from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from config.settings import settings
from src.rag.embeddings import get_embeddings
from src.utils.helpers import logger


def get_vector_store(force_recreate: bool = False) -> Chroma:
    """
    Get or create the ChromaDB vector store.

    If a persisted store already exists at CHROMA_DB_PATH, it loads that.
    Otherwise, returns an empty store (call add_documents() to populate).

    Args:
        force_recreate: If True, deletes existing store and creates a fresh one.

    Returns:
        Chroma vector store instance
    """
    persist_dir = str(settings.chroma_db_dir)

    if force_recreate and Path(persist_dir).exists():
        import shutil
        shutil.rmtree(persist_dir)
        logger.info("Deleted existing ChromaDB store for recreation.")

    vector_store = Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )
    return vector_store


def add_documents_to_store(
    documents: List[Document],
    force_recreate: bool = False,
) -> Chroma:
    """
    Embed and store document chunks into ChromaDB.

    This is called during ingestion (ingest.py). For each document chunk:
    1. The embedding model converts text → vector
    2. ChromaDB stores (vector, text, metadata) together

    Args:
        documents: List of chunked Document objects from document_loader.py
        force_recreate: Whether to wipe the store and start fresh

    Returns:
        Populated Chroma vector store
    """
    if not documents:
        raise ValueError("No documents provided to index.")

    logger.info(f"Indexing {len(documents)} chunks into ChromaDB...")

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        collection_name=settings.chroma_collection_name,
        persist_directory=str(settings.chroma_db_dir),
    )

    logger.info(
        f"Successfully indexed {len(documents)} chunks. "
        f"Stored at: {settings.chroma_db_path}"
    )
    return vector_store


def get_retriever(search_type: str = "similarity") -> VectorStoreRetriever:
    """
    Get a retriever from the vector store.

    A LangChain Retriever wraps a vector store and provides a standard
    .get_relevant_documents(query) interface used by RAG chains.

    Args:
        search_type: "similarity" (standard cosine) or "mmr" 
                     (MMR = Maximum Marginal Relevance, reduces redundancy 
                     by penalizing chunks too similar to already-selected ones)

    Returns:
        VectorStoreRetriever configured for Medicaid document search
    """
    vector_store = get_vector_store()

    # Check if the store has documents
    count = vector_store._collection.count()
    if count == 0:
        logger.warning(
            "ChromaDB is empty! Run `python ingest.py` first to index documents."
        )

    logger.info(f"Retriever ready. ChromaDB has {count} stored chunks.")

    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": settings.retriever_top_k},
    )
