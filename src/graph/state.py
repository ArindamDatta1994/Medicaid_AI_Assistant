"""
src/graph/state.py
───────────────────
Defines the state object that flows through the LangGraph workflow.

WHAT IS LANGGRAPH STATE?
In LangGraph, every node in the graph reads from and writes to a shared "State".
The State is a TypedDict (typed dictionary) that carries all information
through the entire workflow.

Think of it like a baton in a relay race — each node reads what it needs
from the baton, does its work, and passes an updated baton to the next node.

WHY TypedDict?
TypedDict gives you type hints and IDE autocompletion without runtime overhead.
LangGraph uses Annotated fields with `add_messages` for message accumulation.
"""

from typing import TypedDict, List, Optional, Annotated
from langchain_core.documents import Document
import operator


class MedicaidState(TypedDict):
    """
    The shared state object passed between all nodes in the LangGraph workflow.

    Fields:
        question        : The original user question (never modified)
        route           : Which agent path to take ("rag", "eligibility", "general")
        retrieved_docs  : Document chunks retrieved from ChromaDB
        draft_answer    : Intermediate answer produced by the active agent
        final_answer    : Polished final answer after synthesis
        sources         : List of source document names for transparency
        error           : Error message if something goes wrong (optional)
    """

    # The original user question — set at entry, never changed
    question: str

    # Routing decision — set by router node
    route: str  # "rag" | "eligibility" | "general"

    # Retrieved documents from vector store — set by retrieval node
    retrieved_docs: List[Document]

    # Draft answer from the active agent node
    draft_answer: str

    # Final polished answer — set by synthesizer node
    final_answer: str

    # Source document names for transparency
    sources: List[str]

    # Error field — populated if any node fails
    error: Optional[str]
