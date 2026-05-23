"""
main.py
────────
Main entry point — launches the MediGuide AI interactive CLI chatbot.

FEATURES:
- Beautiful Rich terminal UI
- Uses the full LangGraph multi-agent workflow
- Shows routing decisions and source documents
- Supports special commands: /help, /tools, /quit, /clear

USAGE:
    python main.py
"""

import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.rule import Rule
from rich.markdown import Markdown
from rich import print as rprint

from config.settings import settings
from src.graph.workflow import run_query
from src.tools.medicaid_tools import (
    fpl_calculator,
    check_medicaid_expansion,
    check_medicaid_coverage,
)


console = Console()

# ─────────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────

def print_banner():
    """Print the application banner."""
    banner = Text()
    banner.append("  MediGuide AI  ", style="bold white on blue")
    banner.append("  Medicaid Intelligence Assistant", style="dim")

    console.print()
    console.print(Panel.fit(
        "[bold cyan]🏥 MediGuide AI[/bold cyan]\n"
        "[dim]Medicaid Eligibility & Benefits Assistant[/dim]\n\n"
        "[dim]Powered by LangChain · LangGraph · RAG · Groq[/dim]\n\n"
        "Type [bold green]/help[/bold green] for commands, [bold red]/quit[/bold red] to exit.",
        border_style="blue",
        padding=(1, 4),
    ))
    console.print()


def print_help():
    """Print help text."""
    table = Table(title="Available Commands", border_style="blue", show_header=True)
    table.add_column("Command", style="bold green")
    table.add_column("Description")

    table.add_row("/help", "Show this help message")
    table.add_row("/tools", "Show available Medicaid tools")
    table.add_row("/fpl <income> <household_size>", "Calculate your FPL percentage")
    table.add_row("/expansion <state>", "Check if your state expanded Medicaid")
    table.add_row("/coverage <service>", "Check if a service is covered by Medicaid")
    table.add_row("/quit or /exit", "Exit the application")

    console.print(table)
    console.print()
    console.print("[dim]Example questions:[/dim]")
    console.print("  • What is the income limit for Medicaid eligibility?")
    console.print("  • Does Medicaid cover dental care for adults?")
    console.print("  • I earn $22,000/year with 2 kids, do I qualify?")
    console.print("  • What is the difference between Medicaid and Medicare?")
    console.print()


def print_response(result: dict):
    """Print a formatted response with metadata."""
    route_colors = {
        "rag": "cyan",
        "eligibility": "yellow",
        "general": "green",
        "unknown": "dim",
    }
    route = result.get("route", "unknown")
    color = route_colors.get(route, "dim")

    # Print route badge
    console.print(f"  [dim]Agent:[/dim] [{color}]{route.upper()}[/{color}]", end="")
    if result.get("sources"):
        console.print(f"  [dim]Sources:[/dim] {', '.join(result['sources'])}", end="")
    console.print()
    console.print()

    # Print the answer
    console.print(Panel(
        Markdown(result.get("final_answer", "No answer generated.")),
        border_style=color,
        title="[bold]MediGuide Response[/bold]",
        title_align="left",
    ))
    console.print()


def handle_tool_command(command: str):
    """Handle /fpl, /expansion, /coverage commands."""
    parts = command.strip().split()

    if parts[0] == "/fpl":
        if len(parts) < 3:
            console.print("[red]Usage: /fpl <annual_income> <household_size>[/red]")
            console.print("[dim]Example: /fpl 25000 3[/dim]")
            return
        try:
            income = float(parts[1].replace(",", ""))
            size = int(parts[2])
            result = fpl_calculator.invoke({"annual_income": income, "household_size": size})
            console.print(Panel(result, title="FPL Calculator", border_style="yellow"))
        except ValueError:
            console.print("[red]Invalid input. Use numbers only.[/red]")

    elif parts[0] == "/expansion":
        if len(parts) < 2:
            console.print("[red]Usage: /expansion <state_name_or_abbreviation>[/red]")
            console.print("[dim]Example: /expansion California  or  /expansion TX[/dim]")
            return
        state = " ".join(parts[1:])
        result = check_medicaid_expansion.invoke({"state_name": state})
        console.print(Panel(result, title="Medicaid Expansion Status", border_style="cyan"))

    elif parts[0] == "/coverage":
        if len(parts) < 2:
            console.print("[red]Usage: /coverage <service_type>[/red]")
            console.print("[dim]Example: /coverage dental  or  /coverage mental health[/dim]")
            return
        service = " ".join(parts[1:])
        result = check_medicaid_coverage.invoke({"service_type": service})
        console.print(Panel(result, title="Coverage Information", border_style="green"))

    elif parts[0] == "/tools":
        table = Table(title="Available Tools", border_style="green")
        table.add_column("Tool", style="bold green")
        table.add_column("Description")
        table.add_row("fpl_calculator", "Calculate income as % of FPL for eligibility assessment")
        table.add_row("check_medicaid_expansion", "Check if a state has expanded Medicaid")
        table.add_row("check_medicaid_coverage", "Check if a service is covered by Medicaid")
        console.print(table)

    console.print()


# ─────────────────────────────────────────────────────────────
# MAIN CHAT LOOP
# ─────────────────────────────────────────────────────────────

def main():
    print_banner()

    # Check if documents are indexed
    from src.rag.vector_store import get_vector_store
    try:
        vs = get_vector_store()
        count = vs._collection.count()
        if count == 0:
            console.print(Panel(
                "[yellow]⚠️  Warning: No documents indexed yet![/yellow]\n\n"
                "Run [bold]python ingest.py[/bold] first to index Medicaid documents.\n"
                "The assistant will have limited knowledge without indexed documents.",
                border_style="yellow"
            ))
            console.print()
    except Exception:
        console.print("[dim]Could not check document index status.[/dim]\n")

    console.print("[dim]Ask me anything about Medicaid...[/dim]\n")

    while True:
        try:
            # Get user input
            user_input = console.input("[bold green]You >[/bold green] ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
                console.print("[dim]Goodbye! Stay healthy. 🏥[/dim]")
                break

            elif user_input.lower() == "/help":
                print_help()
                continue

            elif user_input.lower() in ("/clear", "clear"):
                console.clear()
                print_banner()
                continue

            elif user_input.startswith("/"):
                handle_tool_command(user_input)
                continue

            # Regular question — run through LangGraph workflow
            console.print()
            with console.status("[bold blue]Thinking...[/bold blue]", spinner="dots"):
                result = run_query(user_input)

            print_response(result)

        except KeyboardInterrupt:
            console.print("\n[dim]Use /quit to exit.[/dim]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print("[dim]Please try again.[/dim]")


if __name__ == "__main__":
    main()
