"""
src/graph/workflow.py
──────────────────────
Builds and compiles the LangGraph StateGraph workflow.

WHAT IS LANGGRAPH?
LangGraph is an extension of LangChain for building stateful, multi-actor
applications with LLMs. It models workflows as directed graphs where:
  - Nodes = processing steps (LLM calls, retrievals, logic)
  - Edges = transitions between steps (fixed or conditional)
  - State = shared data bag that flows through the graph

WHY LANGGRAPH OVER PLAIN LANGCHAIN?
- Cycles: LangGraph supports loops (re-routing, retries) — plain chains can't
- State persistence: State is tracked and can be checkpointed
- Branching: Conditional edges allow dynamic routing based on content
- Multi-agent: Multiple specialized agents can collaborate

OUR GRAPH STRUCTURE:
                    ┌─────────┐
           START → │ router  │
                    └────┬────┘
                         │ conditional edge (route_decision)
              ┌──────────┼──────────────┐
              ▼          ▼              ▼
         [retrieve   [retrieve     [general
          + rag]      + elig.]       node]
              │          │              │
              └──────────┴──────────────┘
                         │
                         ▼
                    [synthesizer]
                         │
                         ▼
                        END
"""

from functools import lru_cache

from langgraph.graph import StateGraph, END

from src.graph.state import MedicaidState
from src.graph.nodes import (
    router_node,
    retrieval_node,
    rag_node,
    eligibility_node,
    general_node,
    synthesizer_node,
    error_node,
    route_decision,
)
from src.utils.helpers import logger


def _retrieve_then_rag(state: MedicaidState) -> dict:
    """
    Combined node: retrieve docs + run RAG agent.

    LangGraph nodes can call other node functions directly.
    This combines retrieval + RAG into one logical step for the RAG path.
    """
    updated = retrieval_node(state)
    # Merge retrieved docs into state for the RAG node
    merged_state = {**state, **updated}
    rag_result = rag_node(merged_state)
    return {**updated, **rag_result}


def _retrieve_then_eligibility(state: MedicaidState) -> dict:
    """
    Combined node: retrieve docs + run eligibility agent.
    Same pattern as above, but routes to the eligibility specialist.
    """
    updated = retrieval_node(state)
    merged_state = {**state, **updated}
    elig_result = eligibility_node(merged_state)
    return {**updated, **elig_result}


@lru_cache(maxsize=1)
def build_workflow():
    """
    Build and compile the LangGraph StateGraph.

    The compiled graph is cached with @lru_cache so it's only built once
    per application run — building involves validation and compilation overhead.

    GRAPH CONSTRUCTION STEPS:
    1. Create StateGraph with our MedicaidState schema
    2. Add nodes (processing functions)
    3. Add edges (transitions)
    4. Add conditional edges (dynamic branching)
    5. Set entry point
    6. Compile → runnable graph object

    Returns:
        Compiled LangGraph workflow
    """
    logger.info("Building LangGraph workflow...")

    # ── Step 1: Create the graph with our State type ──────────
    graph = StateGraph(MedicaidState)

    # ── Step 2: Add nodes ─────────────────────────────────────
    # Each string name is how we reference the node in edges
    graph.add_node("router", router_node)
    graph.add_node("retrieve_and_rag", _retrieve_then_rag)
    graph.add_node("retrieve_and_eligibility", _retrieve_then_eligibility)
    graph.add_node("general", general_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("error", error_node)

    # ── Step 3: Set the entry point ───────────────────────────
    # Every query starts at the router
    graph.set_entry_point("router")

    # ── Step 4: Add conditional edges from router ─────────────
    # After router_node runs, call route_decision() to determine next node.
    # The dict maps route_decision() return values → node names.
    graph.add_conditional_edges(
        source="router",
        path=route_decision,
        path_map={
            "retrieve_and_rag": "retrieve_and_rag",
            "retrieve_and_eligibility": "retrieve_and_eligibility",
            "general": "general",
        },
    )

    # ── Step 5: Add fixed edges to synthesizer ────────────────
    # All agent paths converge at the synthesizer node
    graph.add_edge("retrieve_and_rag", "synthesizer")
    graph.add_edge("retrieve_and_eligibility", "synthesizer")
    graph.add_edge("general", "synthesizer")

    # ── Step 6: Synthesizer leads to END ─────────────────────
    graph.add_edge("synthesizer", END)

    # ── Step 7: Error node also leads to END ──────────────────
    graph.add_edge("error", END)

    # ── Step 8: Compile the graph ─────────────────────────────
    # compile() validates the graph structure and returns a Runnable
    compiled = graph.compile()
    logger.info("LangGraph workflow compiled successfully.")

    return compiled


def run_query(question: str) -> dict:
    """
    Main entry point for running a question through the full LangGraph workflow.

    Args:
        question: User's Medicaid-related question

    Returns:
        dict containing:
          - "final_answer": The polished response
          - "route": Which agent handled it
          - "sources": Source document names
          - "draft_answer": The pre-synthesis answer (for debugging)
    """
    workflow = build_workflow()

    # Initial state — only question is set, everything else is empty/None
    initial_state: MedicaidState = {
        "question": question,
        "route": "",
        "retrieved_docs": [],
        "draft_answer": "",
        "final_answer": "",
        "sources": [],
        "error": None,
    }

    try:
        logger.info(f"[Workflow] Processing question: '{question[:80]}...'")
        final_state = workflow.invoke(initial_state)

        return {
            "final_answer": final_state.get("final_answer", "No answer generated."),
            "route": final_state.get("route", "unknown"),
            "sources": final_state.get("sources", []),
            "draft_answer": final_state.get("draft_answer", ""),
        }

    except Exception as e:
        logger.error(f"[Workflow] Unhandled error: {e}")
        return {
            "final_answer": f"An unexpected error occurred: {e}",
            "route": "error",
            "sources": [],
            "draft_answer": "",
        }
