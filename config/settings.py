"""
config/settings.py
──────────────────
Central configuration using Pydantic Settings.
All environment variables are loaded here and available across the project.

Usage:
    from config.settings import settings
    print(settings.groq_model_name)
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):
    """
    Application settings loaded from .env file.
    Pydantic automatically validates types and provides defaults.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Groq LLM ─────────────────────────────────────────────
    groq_api_key: str = Field(..., description="Groq API key")
    groq_model_name: str = Field(
        default="llama-3.1-8b-instant",
        description="Groq model to use for inference"
    )

    # ── Embeddings ────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace sentence-transformer model for embeddings"
    )

    # ── Vector Store ──────────────────────────────────────────
    chroma_db_path: str = Field(
        default="./chroma_db",
        description="Path to persist ChromaDB on disk"
    )
    chroma_collection_name: str = Field(
        default="medicaid_docs",
        description="ChromaDB collection name for Medicaid documents"
    )

    # ── Documents ─────────────────────────────────────────────
    documents_path: str = Field(
        default="./data/documents",
        description="Folder containing Medicaid source documents"
    )

    # ── Retrieval ─────────────────────────────────────────────
    retriever_top_k: int = Field(
        default=4,
        description="Number of document chunks to retrieve per query"
    )
    chunk_size: int = Field(
        default=800,
        description="Characters per document chunk"
    )
    chunk_overlap: int = Field(
        default=150,
        description="Overlap characters between adjacent chunks"
    )

    # ── App ───────────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    app_name: str = Field(default="MediGuide AI")

    @property
    def chroma_db_dir(self) -> Path:
        """Returns ChromaDB path as a Path object."""
        return Path(self.chroma_db_path)

    @property
    def documents_dir(self) -> Path:
        """Returns documents path as a Path object."""
        return Path(self.documents_path)


# Singleton instance — import this everywhere
settings = Settings()
