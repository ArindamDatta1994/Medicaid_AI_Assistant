"""
src/graph/nodes.py
───────────────────
All node functions for the LangGraph workflow.

WHAT ARE NODES?
In LangGraph, a "node" is just a Python function that:
  - Takes the current State as input
  - Returns a dict of State fields to update

The graph engine merges returned dicts back into the State automatically.

NODE OVERVIEW:
  1. router_node      → Classifies query → sets state["route"]
  2. retrieval_node   → Fetches docs from ChromaDB → sets state["retrieved_docs"]
  3. rag_node         → Answers from retrieved docs → sets state["draft_answer"]
  4. eligibility_node → Assesses eligibility → sets state["draft_answer"]
  5. general_node     → Handles off-topic queries → sets state["draft_answer"]
  6. synthesizer_node → Polishes draft → sets state["final_answer"]
  7. error_node       → Handles failures → sets state["final_answer"]
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from pathlib import Path

from config.settings import settings
from src.graph.state import MedicaidState
from src.rag.vector_store import get_retriever
from src.utils.prompts import (
    router_prompt,
    rag_prompt,
    eligibility_prompt,
    general_prompt,
    synthesizer_prompt,
)
from src.utils.helpers import format_docs, logger


def _get_llm() -> ChatGroq:
    """Helper: returns the Groq LLM instance."""
    return ChatGroq(
        model=settings.groq_model_name,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=1024,
    )


# ─────────────────────────────────────────────────────────────
# NODE 1: ROUTER
# ─────────────────────────────────────────────────────────────
def router_node(state: MedicaidState) -> dict:
    """
    Classifies the user's question and sets the routing decision.

    Uses the LLM with a classification prompt that returns one word:
    "rag", "eligibility", or "general"

    This is a key LangGraph pattern: a node that only sets the "route"
    field, which a conditional edge then uses to branch the graph.
    """
    logger.info(f"[Router] Routing question: '{state['question'][:80]}...'")

    llm = _get_llm()
    chain = router_prompt | llm | StrOutputParser()

    try:
        route = chain.invoke({"question": state["question"]}).strip().lower()

        # Normalize: ensure we only return valid routes
        if route not in ("rag", "eligibility", "general"):
            logger.warning(f"[Router] Unexpected route '{route}', defaulting to 'rag'")
            route = "rag"

        logger.info(f"[Router] Routed to: '{route}'")
        return {"route": route}

    except Exception as e:
        logger.error(f"[Router] Error: {e}")
        return {"route": "rag", "error": str(e)}


# ─────────────────────────────────────────────────────────────
# NODE 2: RETRIEVAL
# ─────────────────────────────────────────────────────────────
def retrieval_node(state: MedicaidState) -> dict:
    """
    Retrieves relevant document chunks from ChromaDB.

    This node is called before both the RAG agent and the Eligibility agent,
    since both benefit from grounded document context.

    The retriever performs approximate nearest-neighbor search using
    cosine similarity between the query embedding and stored chunk embeddings.
    """
    logger.info(f"[Retrieval] Searching for: '{state['question'][:80]}...'")

    try:
        retriever = get_retriever()
        docs = retriever.invoke(state["question"])

        # Extract source names for transparency
        sources = list({
            Path(doc.metadata.get("source", "Unknown")).name
            for doc in docs
        })

        logger.info(f"[Retrieval] Found {len(docs)} relevant chunks from: {sources}")
        return {
            "retrieved_docs": docs,
            "sources": sources,
        }

    except Exception as e:
        logger.error(f"[Retrieval] Error: {e}")
        return {
            "retrieved_docs": [],
            "sources": [],
            "error": str(e),
        }


# ─────────────────────────────────────────────────────────────
# NODE 3: RAG AGENT
# ─────────────────────────────────────────────────────────────
def rag_node(state: MedicaidState) -> dict:
    """
    Generates an answer using RAG — grounded in the retrieved documents.

    Uses the pre-retrieved docs from state["retrieved_docs"] as context.
    This is where LangGraph shines: the retrieval work was done in the
    previous node, so this node focuses purely on generation.
    """
    logger.info("[RAG Agent] Generating answer from retrieved documents...")

    if not state.get("retrieved_docs"):
        return {
            "draft_answer": (
                "I couldn't find specific information about this in the Medicaid documents. "
                "Please try rephrasing or check with your state Medicaid office directly."
            )
        }

    llm = _get_llm()
    chain = rag_prompt | llm | StrOutputParser()

    context = format_docs(state["retrieved_docs"])

    try:
        answer = chain.invoke({
            "context": context,
            "question": state["question"],
        })
        return {"draft_answer": answer}

    except Exception as e:
        logger.error(f"[RAG Agent] Error: {e}")
        return {"draft_answer": f"Error generating answer: {e}", "error": str(e)}


# ─────────────────────────────────────────────────────────────
# NODE 4: ELIGIBILITY AGENT
# ─────────────────────────────────────────────────────────────
def eligibility_node(state: MedicaidState) -> dict:
    """
    Specialized node for eligibility assessment questions.

    Uses a dedicated system prompt with FPL tables and eligibility logic.
    Also uses retrieved docs as supplemental context.
    """
    logger.info("[Eligibility Agent] Assessing eligibility...")

    llm = _get_llm()
    chain = eligibility_prompt | llm | StrOutputParser()

    # Use retrieved docs as additional context if available
    context = format_docs(state.get("retrieved_docs", []))

    try:
        answer = chain.invoke({
            "context": context or "No additional context retrieved.",
            "question": state["question"],
        })
        return {"draft_answer": answer}

    except Exception as e:
        logger.error(f"[Eligibility Agent] Error: {e}")
        return {"draft_answer": f"Error assessing eligibility: {e}", "error": str(e)}


# ─────────────────────────────────────────────────────────────
# NODE 5: GENERAL NODE
# ─────────────────────────────────────────────────────────────
def general_node(state: MedicaidState) -> dict:
    """
    Handles off-topic or greeting messages.
    Skips retrieval entirely — no documents needed.
    """
    logger.info("[General Node] Handling general/off-topic query...")

    llm = _get_llm()
    chain = general_prompt | llm | StrOutputParser()

    try:
        answer = chain.invoke({"question": state["question"]})
        return {"draft_answer": answer}

    except Exception as e:
        logger.error(f"[General Node] Error: {e}")
        return {"draft_answer": "Hello! I'm MediGuide, here to help with Medicaid questions."}


# ─────────────────────────────────────────────────────────────
# NODE 6: SYNTHESIZER
# ─────────────────────────────────────────────────────────────
def synthesizer_node(state: MedicaidState) -> dict:
    """
    Final node: polishes the draft answer into a clean, empathetic response.

    This is a second LLM call that acts as a "reviewer" — ensuring tone,
    clarity, and structure are consistent regardless of which agent produced
    the draft.

    It's optional but demonstrates the LangGraph pattern of multi-step
    agent workflows where each step refines the output.
    """
    logger.info("[Synthesizer] Polishing draft answer...")

    draft = state.get("draft_answer", "")
    if not draft:
        return {"final_answer": "I'm sorry, I couldn't generate a response. Please try again."}

    llm = _get_llm()
    chain = synthesizer_prompt | llm | StrOutputParser()

    try:
        final = chain.invoke({"draft_answer": draft})
        return {"final_answer": final}

    except Exception as e:
        logger.error(f"[Synthesizer] Error: {e}")
        # Fall back to draft if polishing fails
        return {"final_answer": draft}


# ─────────────────────────────────────────────────────────────
# NODE 7: ERROR HANDLER
# ─────────────────────────────────────────────────────────────
def error_node(state: MedicaidState) -> dict:
    """
    Fallback node for unrecoverable errors.
    Returns a friendly error message.
    """
    error = state.get("error", "Unknown error")
    logger.error(f"[Error Node] Handling error: {error}")
    return {
        "final_answer": (
            "I encountered an issue processing your question. "
            "Please try again. If the problem persists, check that your "
            "GROQ_API_KEY is set and documents have been ingested.\n\n"
            f"Technical detail: {error}"
        )
    }


# ─────────────────────────────────────────────────────────────
# CONDITIONAL EDGE FUNCTION
# ─────────────────────────────────────────────────────────────
def route_decision(state: MedicaidState) -> str:
    """
    This function is used as a conditional edge in LangGraph.

    After the router_node sets state["route"], the graph calls this function
    to decide which node to go to next.

    Returns:
        Node name string: "retrieve_and_rag", "retrieve_and_eligibility", or "general"
    """
    route = state.get("route", "rag")
    logger.info(f"[Edge] Branching to: '{route}'")

    if route == "eligibility":
        return "retrieve_and_eligibility"
    elif route == "general":
        return "general"
    else:
        return "retrieve_and_rag"
