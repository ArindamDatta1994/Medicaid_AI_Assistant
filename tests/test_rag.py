"""
tests/test_rag.py
──────────────────
Unit tests for the RAG pipeline components.

Run with: pytest tests/test_rag.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from src.rag.document_loader import load_documents, split_documents, load_and_split
from src.utils.helpers import format_docs


# ─────────────────────────────────────────────────────────────
# DOCUMENT LOADER TESTS
# ─────────────────────────────────────────────────────────────

class TestDocumentLoader:
    """Tests for document loading and chunking."""

    def test_split_documents_creates_chunks(self):
        """Verify that long documents are split into multiple chunks."""
        # Create a mock document longer than chunk_size
        long_text = "This is a test sentence about Medicaid. " * 100
        docs = [Document(page_content=long_text, metadata={"source": "test.txt"})]

        chunks = split_documents(docs)

        assert len(chunks) > 1, "Long document should produce multiple chunks"
        assert all(isinstance(c, Document) for c in chunks)

    def test_split_preserves_metadata(self):
        """Chunk metadata should preserve the original source."""
        docs = [Document(
            page_content="Medicaid is a healthcare program. " * 50,
            metadata={"source": "/path/to/medicaid.txt"}
        )]

        chunks = split_documents(docs)

        for chunk in chunks:
            assert chunk.metadata.get("source") == "/path/to/medicaid.txt"

    def test_load_from_nonexistent_path(self, tmp_path):
        """Loading from empty directory returns empty list."""
        docs = load_documents(str(tmp_path))
        assert docs == []

    def test_load_txt_file(self, tmp_path):
        """Should successfully load a .txt file."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Medicaid covers hospital services for eligible individuals.")

        docs = load_documents(str(tmp_path))

        assert len(docs) == 1
        assert "Medicaid" in docs[0].page_content


# ─────────────────────────────────────────────────────────────
# FORMAT DOCS TESTS
# ─────────────────────────────────────────────────────────────

class TestFormatDocs:
    """Tests for the format_docs utility."""

    def test_format_docs_empty(self):
        """Empty document list returns empty string."""
        result = format_docs([])
        assert result == ""

    def test_format_docs_single(self):
        """Single document is formatted with document header."""
        doc = Document(
            page_content="Medicaid is a joint federal-state program.",
            metadata={"source": "/docs/medicaid.txt"}
        )
        result = format_docs([doc])

        assert "Document 1" in result
        assert "medicaid.txt" in result
        assert "joint federal-state program" in result

    def test_format_docs_multiple(self):
        """Multiple documents are separated with dividers."""
        docs = [
            Document(page_content="First chunk.", metadata={"source": "a.txt"}),
            Document(page_content="Second chunk.", metadata={"source": "b.txt"}),
        ]
        result = format_docs(docs)

        assert "Document 1" in result
        assert "Document 2" in result
        assert "---" in result


# ─────────────────────────────────────────────────────────────
# INTEGRATION TEST (requires GROQ_API_KEY + indexed docs)
# ─────────────────────────────────────────────────────────────

@pytest.mark.integration
class TestRAGChainIntegration:
    """
    Integration tests that require:
    - GROQ_API_KEY in .env
    - Documents indexed in ChromaDB (run ingest.py first)
    
    Run with: pytest tests/test_rag.py -v -m integration
    """

    def test_rag_query_returns_answer(self):
        """RAG chain should return a non-empty answer for a Medicaid question."""
        from src.chains.rag_chain import run_rag_query

        result = run_rag_query("What is Medicaid?")

        assert "answer" in result
        assert len(result["answer"]) > 50
        assert "source_docs" in result

    def test_rag_query_about_eligibility(self):
        """RAG chain should retrieve income-related chunks for eligibility questions."""
        from src.chains.rag_chain import run_rag_query

        result = run_rag_query("What are the income limits for Medicaid?")

        assert "answer" in result
        # Should mention FPL or income in the answer
        answer_lower = result["answer"].lower()
        assert any(kw in answer_lower for kw in ["fpl", "income", "poverty", "percent"])
