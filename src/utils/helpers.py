"""
src/utils/helpers.py
─────────────────────
Utility functions used across the project.
"""

import logging
import sys
from pathlib import Path
from config.settings import settings


def setup_logging() -> logging.Logger:
    """
    Configure and return the application logger.
    Uses Rich for beautiful console output.
    """
    from rich.logging import RichHandler

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
    )
    logger = logging.getLogger("mediguide")
    return logger


def format_docs(docs: list) -> str:
    """
    Format a list of LangChain Document objects into a single context string.
    This string is injected into the RAG prompt as {context}.

    Args:
        docs: List of Document objects returned by the retriever

    Returns:
        A formatted string with each doc's content and source metadata.
    """
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        # Extract just the filename, not the full path
        source_name = Path(source).name if source != "Unknown" else source
        formatted.append(
            f"[Document {i} — Source: {source_name}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


def truncate_text(text: str, max_chars: int = 500) -> str:
    """Truncate text for display purposes."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


logger = setup_logging()
