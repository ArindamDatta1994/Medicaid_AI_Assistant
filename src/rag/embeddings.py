"""
src/rag/embeddings.py
──────────────────────
Sets up the embedding model used to convert text → vectors.

WHY EMBEDDINGS?
Embeddings transform text into high-dimensional numerical vectors (arrays of floats).
Similar texts produce vectors that are "close" in vector space (measured by cosine similarity).

WHY HuggingFace (local)?
- Free — no API key, no per-call costs
- Fast for small/medium loads
- all-MiniLM-L6-v2 is a compact 22M parameter model, great for semantic search

HOW IT FITS IN RAG:
  1. At ingestion: each document chunk → vector → stored in ChromaDB
  2. At query time: user question → vector → search ChromaDB for nearest neighbors
"""

from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings
from src.utils.helpers import logger


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Returns a cached HuggingFace embedding model.

    @lru_cache ensures the model is only loaded ONCE — loading embedding
    models is expensive (downloading weights, initializing CUDA/CPU backend).

    Returns:
        HuggingFaceEmbeddings instance ready for use
    """
    logger.info(f"Loading embedding model: {settings.embedding_model}")

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},  # Change to "cuda" if you have a GPU
        encode_kwargs={
            "normalize_embeddings": True,  # L2 normalize for cosine similarity
            "batch_size": 32,
        },
    )

    logger.info("Embedding model loaded successfully.")
    return embeddings
