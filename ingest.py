"""
ingest.py
──────────
Document ingestion script — run this ONCE (or when you add new documents).

WHAT THIS DOES:
1. Loads all .txt and .pdf files from data/documents/
2. Splits them into overlapping chunks
3. Embeds each chunk using HuggingFace sentence-transformers
4. Stores embeddings + text in ChromaDB (persisted to disk)

After running this, main.py can retrieve relevant chunks at query time.

USAGE:
    python ingest.py                  # Normal ingestion
    python ingest.py --recreate       # Wipe ChromaDB and re-index everything
    python ingest.py --docs /my/path  # Custom documents folder
"""

import sys
import argparse
from pathlib import Path

# Add project root to Python path so imports work from project root
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich import print as rprint

from config.settings import settings
from src.rag.document_loader import load_and_split
from src.rag.vector_store import add_documents_to_store


console = Console()


def main(recreate: bool = False, docs_path: str | None = None):
    """Main ingestion pipeline."""

    console.print(Panel.fit(
        "[bold cyan]MediGuide AI — Document Ingestion[/bold cyan]\n"
        "[dim]Indexing Medicaid documents into ChromaDB...[/dim]",
        border_style="cyan"
    ))

    # ── Step 1: Load & Chunk Documents ────────────────────────
    console.print("\n[bold yellow]Step 1:[/bold yellow] Loading documents...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading and chunking documents...", total=None)
        chunks = load_and_split(docs_path)
        progress.remove_task(task)

    if not chunks:
        console.print(
            f"[bold red]No documents found![/bold red]\n"
            f"Add .txt or .pdf files to: [cyan]{settings.documents_path}[/cyan]"
        )
        sys.exit(1)

    console.print(f"[green]✓[/green] Loaded [bold]{len(chunks)}[/bold] document chunks.")

    # ── Step 2: Embed & Store in ChromaDB ─────────────────────
    console.print("\n[bold yellow]Step 2:[/bold yellow] Embedding and indexing...")
    console.print("[dim](This may take a moment — embedding model loading on first run)[/dim]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding chunks and storing in ChromaDB...", total=None)
        vector_store = add_documents_to_store(chunks, force_recreate=recreate)
        progress.remove_task(task)

    # ── Step 3: Verify ─────────────────────────────────────────
    count = vector_store._collection.count()
    console.print(f"[green]✓[/green] ChromaDB now contains [bold]{count}[/bold] vectors.")

    # ── Summary ────────────────────────────────────────────────
    console.print(Panel.fit(
        f"[bold green]Ingestion Complete![/bold green]\n\n"
        f"📄 Chunks indexed: [cyan]{count}[/cyan]\n"
        f"💾 Stored at:      [cyan]{settings.chroma_db_path}[/cyan]\n"
        f"🔍 Collection:     [cyan]{settings.chroma_collection_name}[/cyan]\n\n"
        f"You can now run: [bold]python main.py[/bold]",
        border_style="green"
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Medicaid documents into ChromaDB.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete existing ChromaDB and re-index all documents"
    )
    parser.add_argument(
        "--docs",
        type=str,
        default=None,
        help="Path to documents folder (default: from .env)"
    )
    args = parser.parse_args()
    main(recreate=args.recreate, docs_path=args.docs)
