"""Interactive CLI runner for the Talent Market Scout Agent.

Handles LangGraph `interrupt()` pauses seamlessly and resumes on the exact same
`thread_id` via `Command(resume=...)`.

Example usage:
    .venv\\Scripts\\python.exe -m talent_scout.cli --role "Data Analyst" --location "Bangalore, India"
    .venv\\Scripts\\python.exe -m talent_scout.cli --role "Engineer" --location "Texas"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import uuid
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from talent_scout.config import MAX_SEARCH_RETRIES, REPO_ROOT
from talent_scout.graph import build_graph
from talent_scout.memory import PersistentMemoryStore
from talent_scout.models import HiringRequest, JobPosting, MarketBrief, SearchPlan
from talent_scout.renderer import save_brief_artifacts

console = Console()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="talent-scout",
        description="Human-in-the-loop Talent Market Scout Agent (LangGraph + LangChain).",
    )
    parser.add_argument("--role", type=str, help="Target job role, e.g. 'Data Analyst'")
    parser.add_argument("--location", type=str, help="Target location, e.g. 'Bangalore, India'")
    parser.add_argument("--seniority", type=str, default=None, help="Optional seniority level")
    parser.add_argument(
        "--work-mode",
        choices=["remote", "hybrid", "onsite", "any"],
        default=None,
        help="Optional work mode",
    )
    parser.add_argument("--currency", type=str, default=None, help="Optional currency code (e.g. INR, USD)")
    parser.add_argument("--notes", type=str, default=None, help="Optional extra hiring context")
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Optional LangGraph thread_id (auto-generated UUID if omitted)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to save brief.json and brief.md artifacts",
    )
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable optional 2nd HITL pause to approve or edit the SearchPlan before fetching",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="default",
        help="User ID for LangGraph Store long-term preference memory (e.g. currency)",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable persistent disk backing for the LangGraph Store (use clean in-memory store)",
    )
    return parser.parse_args(argv)


def _handle_interrupt(interrupt_payload: dict[str, Any]) -> Any:
    """Render an interrupt payload cleanly in the terminal and collect user input."""
    interrupt_type = interrupt_payload.get("type", "clarification")

    if interrupt_type == "clarification":
        reason = interrupt_payload.get("reason", "")
        questions = interrupt_payload.get("questions", [])

        body = f"[bold yellow]Why I paused:[/bold yellow] {reason}\n\n"
        for idx, q in enumerate(questions, start=1):
            body += f"[bold cyan]{idx}.[/bold cyan] {q}\n"
        body += "\n[dim](Tip: press Enter on any question to leave it open / let the agent assume.)[/dim]"

        console.print(Panel(body, title="Human-in-the-Loop Clarification", border_style="yellow"))

        answers: dict[str, str] = {}
        for idx, q in enumerate(questions, start=1):
            ans = Prompt.ask(f"[cyan]Answer {idx}[/cyan]", default="")
            answers[q] = ans.strip()
        return answers

    if interrupt_type == "plan_approval":
        plan = interrupt_payload.get("search_plan") or {}
        body = (
            f"[bold]Country:[/bold] {plan.get('country_code')}\n"
            f"[bold]Title Variants:[/bold] {', '.join(plan.get('title_variants') or [])}\n"
            f"[bold]Location:[/bold] {plan.get('location') or 'country-wide'}\n"
            f"[bold]Max Days Old:[/bold] {plan.get('max_days_old')}\n"
            f"[bold]Target Postings:[/bold] {plan.get('target_postings')}\n"
            f"[bold]Rationale:[/bold] {plan.get('rationale', '')}"
        )
        console.print(Panel(body, title="HITL Pause #2 — Search Plan Approval", border_style="cyan"))
        approve = Prompt.ask("Approve this search plan as-is?", choices=["y", "n"], default="y")
        if approve.lower() == "y":
            return {"approved": True}

        titles_str = Prompt.ask(
            "Title variants (comma-separated, press Enter to keep current)",
            default="",
        ).strip()
        loc_str = Prompt.ask(
            "Location (press Enter to keep current, or type 'country-wide' to clear)",
            default="",
        ).strip()
        days_str = Prompt.ask(
            "Max days old (press Enter to keep current)",
            default="",
        ).strip()

        overrides: dict[str, Any] = {}
        if titles_str:
            overrides["title_variants"] = [t.strip() for t in titles_str.split(",") if t.strip()]
        if loc_str:
            overrides["location"] = "" if loc_str.lower() == "country-wide" else loc_str
        if days_str.isdigit():
            overrides["max_days_old"] = int(days_str)
        return overrides or {"approved": True}

    # Generic fallback for future interrupt types
    console.print(Panel(str(interrupt_payload), title=f"Agent Pause ({interrupt_type})", border_style="yellow"))
    return Prompt.ask("Your response", default="")


def _render_phase_summary(state: dict[str, Any], thread_id: str) -> None:
    """Display the current run state cleanly (will expand to render the full brief in Phase 4)."""
    refined: HiringRequest | None = state.get("refined_request")
    plan: SearchPlan | None = state.get("search_plan")
    postings: list[JobPosting] = state.get("postings") or []
    executed_queries: list[str] = state.get("executed_queries") or []
    qa_list = state.get("clarification_qa") or []
    assumptions = state.get("assumptions") or []
    api_errors = state.get("api_errors") or []
    run_log = state.get("run_log") or []

    table = Table(title=f"Talent Market Scout — Run Summary (thread: {thread_id[:8]})", show_header=False)
    table.add_column("Field", style="bold cyan", width=22)
    table.add_column("Value")

    table.add_row("Clear on intake?", "Yes (skipped pause)" if state.get("is_request_clear") else "No (paused for HITL)")
    if refined:
        table.add_row("Refined Role", refined.role)
        table.add_row("Refined Location", refined.location)
        if refined.seniority:
            table.add_row("Seniority", refined.seniority)
        if refined.work_mode:
            table.add_row("Work Mode", refined.work_mode)
        if refined.currency:
            table.add_row("Currency", refined.currency)

    if qa_list:
        qa_text = "\n".join(f"• {qa.question} → {qa.answer or '(skipped)'}" for qa in qa_list)
        table.add_row("Clarification Q&A", qa_text)

    if plan:
        table.add_row(
            "Final Search Plan",
            f"country={plan.country_code} | titles={', '.join(plan.title_variants)} | "
            f"location={plan.location or 'country-wide'} | last {plan.max_days_old}d",
        )
        table.add_row(
            "Search Retries Used",
            f"{state.get('search_retries', 0)} / {MAX_SEARCH_RETRIES}",
        )

    if executed_queries:
        table.add_row("Tool Queries Run", "\n".join(f"• {q}" for q in executed_queries))

    disclosed = sum(
        1
        for p in postings
        if (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted
    )
    table.add_row(
        "Postings Fetched",
        f"raw={state.get('raw_postings_count', 0)} | unique={len(postings)} | "
        f"employer-disclosed pay={disclosed}",
    )

    if api_errors:
        table.add_row("API Errors", "\n".join(f"• {e}" for e in api_errors))

    if assumptions:
        table.add_row("Assumptions & Caveats", "\n".join(f"• {a}" for a in assumptions))

    console.print()
    console.print(table)

    if postings:
        sample_lines = []
        for idx, p in enumerate(postings[:3], start=1):
            sal = (
                f"{p.currency} {p.salary_min:,.0f}-{p.salary_max:,.0f}"
                if (p.salary_min and p.salary_max)
                else (f"{p.currency} {p.salary_min:,.0f}+" if p.salary_min else "No salary listed")
            )
            tag = " (predicted)" if p.salary_is_predicted and (p.salary_min or p.salary_max) else ""
            sample_lines.append(f"{idx}. {escape(p.title)} @ {escape(p.company)} ({escape(p.location)}) — {sal}{tag}")
        console.print(
            Panel(
                "\n".join(sample_lines),
                title="Sample Fetched Postings (Top 3)",
                border_style="green",
            )
        )

    markdown_brief: str | None = state.get("markdown_brief")
    if markdown_brief:
        console.print()
        console.print(
            Panel(
                Markdown(markdown_brief),
                title="Generated Talent Market Brief",
                border_style="magenta",
            )
        )

    if run_log:
        console.print(
            Panel(
                "\n".join(f"• {escape(entry)}" for entry in run_log),
                title="Graph Execution Trace",
                border_style="blue",
            )
        )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    role = args.role or Prompt.ask("[bold]Target job role[/bold]")
    location = args.location or Prompt.ask("[bold]Target location[/bold]")

    request = HiringRequest(
        role=role,
        location=location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        raw_notes=args.notes,
    )

    thread_id = args.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id, "user_id": args.user_id}}
    memory_path = None if args.no_memory else (REPO_ROOT / ".talent_scout_memory.json")
    store = PersistentMemoryStore(persistence_path=memory_path)
    graph = build_graph(store=store, enable_plan_approval=args.approve_plan)

    console.print(
        Panel(
            f"[bold]Role:[/bold] {request.role}\n[bold]Location:[/bold] {request.location}",
            title="Starting Talent Market Scout Agent",
            border_style="green",
        )
    )

    result = graph.invoke({"request": request}, config=config)

    # Seamlessly support 1 or more HITL interrupts on the same thread_id
    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
        user_reply = _handle_interrupt(payload if isinstance(payload, dict) else {"value": payload})
        console.print("[dim]Resuming graph from checkpoint...[/dim]")
        result = graph.invoke(Command(resume=user_reply), config=config)

    _render_phase_summary(result, thread_id)

    if args.output_dir and isinstance(result.get("market_brief"), MarketBrief):
        json_path, md_path = save_brief_artifacts(
            result["market_brief"],
            result.get("markdown_brief", ""),
            Path(args.output_dir),
        )
        console.print(
            f"\n[bold green]Saved brief artifacts:[/bold green]\n"
            f"  • JSON: {json_path}\n"
            f"  • Markdown: {md_path}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
