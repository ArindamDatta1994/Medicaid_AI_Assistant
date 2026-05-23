"""
src/chains/rag_chain.py
────────────────────────
The core RAG (Retrieval-Augmented Generation) chain built with LangChain LCEL.

WHAT IS LCEL?
LangChain Expression Language (LCEL) uses the pipe operator `|` to chain
components together. Each component's output becomes the next one's input.

THE RAG CHAIN:
  retriever → format_docs → prompt → llm → output_parser
      ↑
  Takes the user question, searches ChromaDB, returns top-K chunks.
  Those chunks become the {context} in the prompt.

WHY RAG?
Without RAG, the LLM would answer from training data alone — which may be
outdated, inaccurate, or hallucinated. RAG grounds responses in your actual
Medicaid documents, making answers more accurate and verifiable.
"""

from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from config.settings import settings
from src.rag.vector_store import get_retriever
from src.utils.prompts import rag_prompt
from src.utils.helpers import format_docs, logger


def get_llm() -> ChatGroq:
    """
    Initialize the Groq LLM.

    Groq provides extremely fast inference (via custom LPU hardware).
    We use llama-3.1-8b-instant which is free and very capable.

    Temperature=0 means deterministic, factual responses — ideal for
    a healthcare information assistant where consistency matters.
    """
    return ChatGroq(
        model=settings.groq_model_name,
        api_key=settings.groq_api_key,
        temperature=0,       # Deterministic for factual healthcare info
        max_tokens=1024,     # Cap response length
    )


def build_rag_chain():
    """
    Build and return the full RAG chain using LangChain LCEL.

    Chain anatomy:
    ┌────────────────────────────────────────────────────────┐
    │  Input: {"question": "What is Medicaid?"}              │
    │                                                         │
    │  Step 1 — RunnableParallel:                            │
    │    - "context": retriever | format_docs                │
    │      → Retrieves top-K chunks, formats them as text    │
    │    - "question": RunnablePassthrough()                  │
    │      → Passes the original question through unchanged  │
    │                                                         │
    │  Step 2 — rag_prompt:                                   │
    │    → Inserts context + question into the prompt template│
    │                                                         │
    │  Step 3 — llm (ChatGroq):                              │
    │    → Sends the filled prompt to Groq API               │
    │                                                         │
    │  Step 4 — StrOutputParser:                             │
    │    → Extracts the string content from the AIMessage    │
    └────────────────────────────────────────────────────────┘

    Returns:
        LCEL chain that accepts {"question": str} and returns str
    """
    retriever = get_retriever()
    llm = get_llm()

    # Build the chain using LCEL pipe syntax
    rag_chain = (
        RunnableParallel({
            "context": retriever | format_docs,  # Retrieve + format chunks
            "question": RunnablePassthrough(),   # Pass question through
        })
        | rag_prompt          # Fill prompt template
        | llm                 # Call Groq LLM
        | StrOutputParser()   # Extract string from AIMessage
    )

    logger.info("RAG chain built successfully.")
    return rag_chain


def run_rag_query(question: str) -> dict:
    """
    Run a question through the RAG chain and return answer + sources.

    Args:
        question: The user's Medicaid question

    Returns:
        dict with "answer" (str) and "source_docs" (list of Document objects)
    """
    retriever = get_retriever()
    chain = build_rag_chain()

    # Retrieve source documents separately (for display/transparency)
    source_docs = retriever.invoke(question)

    # Run the full chain
    answer = chain.invoke(question)

    return {
        "answer": answer,
        "source_docs": source_docs,
    }
