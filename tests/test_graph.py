"""
tests/test_graph.py
────────────────────
Tests for the LangGraph workflow and individual nodes.

Run with: pytest tests/test_graph.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from src.graph.state import MedicaidState
from src.graph.nodes import route_decision


# ─────────────────────────────────────────────────────────────
# STATE TESTS
# ─────────────────────────────────────────────────────────────

class TestMedicaidState:
    """Tests for state schema correctness."""

    def test_state_has_required_fields(self):
        """All required fields exist in MedicaidState."""
        state = MedicaidState(
            question="What is Medicaid?",
            route="rag",
            retrieved_docs=[],
            draft_answer="",
            final_answer="",
            sources=[],
            error=None,
        )
        assert state["question"] == "What is Medicaid?"
        assert state["route"] == "rag"
        assert state["error"] is None


# ─────────────────────────────────────────────────────────────
# ROUTING TESTS
# ─────────────────────────────────────────────────────────────

class TestRouteDecision:
    """Tests for the conditional edge routing function."""

    def test_rag_route(self):
        """Questions routed to 'rag' should go to retrieve_and_rag node."""
        state = MedicaidState(
            question="What does Medicaid cover?",
            route="rag",
            retrieved_docs=[], draft_answer="", final_answer="",
            sources=[], error=None
        )
        assert route_decision(state) == "retrieve_and_rag"

    def test_eligibility_route(self):
        """Eligibility questions should route to retrieve_and_eligibility node."""
        state = MedicaidState(
            question="Do I qualify for Medicaid?",
            route="eligibility",
            retrieved_docs=[], draft_answer="", final_answer="",
            sources=[], error=None
        )
        assert route_decision(state) == "retrieve_and_eligibility"

    def test_general_route(self):
        """General questions should route to general node."""
        state = MedicaidState(
            question="Hello!",
            route="general",
            retrieved_docs=[], draft_answer="", final_answer="",
            sources=[], error=None
        )
        assert route_decision(state) == "general"

    def test_unknown_route_defaults_to_rag(self):
        """Unknown routes should default to RAG path."""
        state = MedicaidState(
            question="Something weird",
            route="unknown_value",
            retrieved_docs=[], draft_answer="", final_answer="",
            sources=[], error=None
        )
        # Should default to retrieve_and_rag
        result = route_decision(state)
        assert result == "retrieve_and_rag"


# ─────────────────────────────────────────────────────────────
# TOOL TESTS
# ─────────────────────────────────────────────────────────────

class TestMedicaidTools:
    """Tests for the custom LangChain tools."""

    def test_fpl_calculator_low_income(self):
        """Very low income should show as below 100% FPL."""
        from src.tools.medicaid_tools import fpl_calculator
        result = fpl_calculator.invoke({"annual_income": 10000, "household_size": 1})
        assert "100%" in result or "LIKELY ELIGIBLE" in result

    def test_fpl_calculator_high_income(self):
        """High income should show as over income."""
        from src.tools.medicaid_tools import fpl_calculator
        result = fpl_calculator.invoke({"annual_income": 200000, "household_size": 2})
        assert "OVER INCOME" in result or "400%" in result

    def test_expansion_check_california(self):
        """California has expanded Medicaid."""
        from src.tools.medicaid_tools import check_medicaid_expansion
        result = check_medicaid_expansion.invoke({"state_name": "CA"})
        assert "HAS expanded" in result

    def test_expansion_check_texas(self):
        """Texas has not expanded Medicaid."""
        from src.tools.medicaid_tools import check_medicaid_expansion
        result = check_medicaid_expansion.invoke({"state_name": "TX"})
        assert "has NOT expanded" in result

    def test_coverage_check_dental(self):
        """Dental coverage info should distinguish children vs adults."""
        from src.tools.medicaid_tools import check_medicaid_coverage
        result = check_medicaid_coverage.invoke({"service_type": "dental"})
        assert "children" in result.lower() or "adults" in result.lower()

    def test_coverage_check_mental_health(self):
        """Mental health is mandatory in all states."""
        from src.tools.medicaid_tools import check_medicaid_coverage
        result = check_medicaid_coverage.invoke({"service_type": "mental health"})
        assert "MANDATORY" in result


# ─────────────────────────────────────────────────────────────
# INTEGRATION TEST
# ─────────────────────────────────────────────────────────────

@pytest.mark.integration
class TestWorkflowIntegration:
    """
    Full workflow integration tests.
    Requires GROQ_API_KEY and indexed documents.
    
    Run with: pytest tests/test_graph.py -v -m integration
    """

    def test_full_workflow_rag_question(self):
        """Full workflow should handle a policy question end-to-end."""
        from src.graph.workflow import run_query

        result = run_query("What services are mandatory under Medicaid?")

        assert "final_answer" in result
        assert len(result["final_answer"]) > 100
        assert result["route"] == "rag"

    def test_full_workflow_eligibility_question(self):
        """Full workflow should route eligibility questions correctly."""
        from src.graph.workflow import run_query

        result = run_query("I earn $18,000 a year and have 1 child. Do I qualify for Medicaid?")

        assert "final_answer" in result
        assert result["route"] == "eligibility"

    def test_full_workflow_general_question(self):
        """Greetings should be handled by the general node."""
        from src.graph.workflow import run_query

        result = run_query("Hello, who are you?")

        assert "final_answer" in result
        assert result["route"] == "general"
