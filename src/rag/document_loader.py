"""
src/rag/document_loader.py
──────────────────────────
Loads documents from the data/documents/ folder and splits them into chunks.

KEY CONCEPTS:
- TextLoader / PyPDFLoader: LangChain document loaders that read files into Document objects
- RecursiveCharacterTextSplitter: splits long documents into overlapping chunks
  so that context isn't lost at chunk boundaries.
  
  Example: chunk_size=800, chunk_overlap=150 means each chunk is ~800 chars,
  and adjacent chunks share 150 chars of overlap.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from src.utils.helpers import logger


def load_documents(docs_path: str | None = None) -> List[Document]:
    """
    Load all supported documents from the documents directory.
    Supports .txt and .pdf files.

    Args:
        docs_path: Override path (uses settings.documents_path by default)

    Returns:
        List of LangChain Document objects (one per file, unsplit)
    """
    path = Path(docs_path or settings.documents_dir)

    if not path.exists():
        logger.warning(f"Documents directory not found: {path}. Creating it.")
        path.mkdir(parents=True, exist_ok=True)
        return []

    documents = []
    supported_extensions = {".txt", ".pdf"}

    for file_path in path.iterdir():
        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:
            if file_path.suffix.lower() == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
            elif file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
            else:
                continue

            docs = loader.load()
            documents.extend(docs)
            logger.info(f"Loaded: {file_path.name} ({len(docs)} page(s))")

        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {e}")

    logger.info(f"Total documents loaded: {len(documents)}")
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split loaded documents into smaller chunks for embedding + retrieval.

    RecursiveCharacterTextSplitter tries to split on paragraph breaks (\\n\\n),
    then sentence breaks (\\n), then words — in that order — to keep semantic
    units together as much as possible.

    Args:
        documents: List of full Document objects

    Returns:
        List of smaller Document chunks, each with source metadata preserved
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],  # Try these separators in order
        length_function=len,
    )

    chunks = splitter.split_documents(documents)
    logger.info(
        f"Split {len(documents)} documents into {len(chunks)} chunks "
        f"(chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})"
    )
    return chunks


def load_and_split(docs_path: str | None = None) -> List[Document]:
    """
    Convenience function: load documents + split into chunks in one call.

    Args:
        docs_path: Optional path override

    Returns:
        List of chunked Document objects ready for embedding
    """
    documents = load_documents(docs_path)
    if not documents:
        logger.warning("No documents found to process.")
        return []
    return split_documents(documents)
