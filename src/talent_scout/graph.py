"""LangGraph StateGraph assembly for the Talent Market Scout Agent.

Full Tier 1 Minimum Bar graph topology (through Phase 4):
    START -> intake
    intake --(route_after_intake)--> clarify | finalize_intake
    clarify -> finalize_intake
    finalize_intake -> plan_search
    plan_search -> fetch_postings               # Seam for Phase 5D optional 2nd pause
    fetch_postings --(route_after_fetch)--> broaden_search | finalize_fetch
    broaden_search -> fetch_postings
    finalize_fetch -> extract_batches           # Seam for Phase 5A LangGraph Send fan-out
    extract_batches -> compute_metrics
    compute_metrics -> write_brief
    write_brief -> END

Extension seams built in from Day 1:
- `checkpointer` defaults to allowlisted `MemorySaver()` so paused runs resume on `thread_id`.
- `store` parameter is already wired into `.compile(checkpointer=..., store=...)` for Tier 3
  cross-run preference memory (Phase 5C).
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from talent_scout.nodes import (
    broaden_search_node,
    clarify_node,
    compute_metrics_node,
    extract_batches_node,
    fetch_postings_node,
    finalize_fetch_node,
    finalize_intake_node,
    intake_node,
    plan_search_node,
    route_after_fetch,
    route_after_intake,
    write_brief_node,
)
from talent_scout.state import ScoutState

# Explicitly allow our Pydantic models in LangGraph's msgpack checkpointer
# so checkpoint deserialization is future-proof and warning-free.
ALLOWED_CHECKPOINT_MODELS = [
    ("talent_scout.models", "HiringRequest"),
    ("talent_scout.models", "ClarificationQA"),
    ("talent_scout.models", "SearchPlan"),
    ("talent_scout.models", "JobPosting"),
    ("talent_scout.models", "PostingExtraction"),
    ("talent_scout.models", "MarketBrief"),
    ("talent_scout.models", "MarketInsight"),
    ("talent_scout.models", "MarketRecommendations"),
    ("talent_scout.models", "RunNotes"),
]


def create_default_checkpointer() -> MemorySaver:
    """Create a MemorySaver with our Pydantic models explicitly allowlisted."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)
    return MemorySaver(serde=serde)


def build_graph(*, checkpointer: Any | None = None, store: Any | None = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    # Step 1 & 2: Intake + HITL Clarification
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("finalize_intake", finalize_intake_node)

    # Step 3: Search Plan + Tool-Calling Fetch + Bounded Broadening Loop
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("finalize_fetch", finalize_fetch_node)

    # Step 4 & 5: Batched Extraction + Deterministic Analytics + Structured Brief
    builder.add_node("extract_batches", extract_batches_node)
    builder.add_node("compute_metrics", compute_metrics_node)
    builder.add_node("write_brief", write_brief_node)

    # Edges
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "continue": "finalize_intake",
        },
    )
    builder.add_edge("clarify", "finalize_intake")
    builder.add_edge("finalize_intake", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden": "broaden_search",
            "continue": "finalize_fetch",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("finalize_fetch", "extract_batches")
    builder.add_edge("extract_batches", "compute_metrics")
    builder.add_edge("compute_metrics", "write_brief")
    builder.add_edge("write_brief", END)

    active_checkpointer = (
        checkpointer if checkpointer is not None else create_default_checkpointer()
    )
    return builder.compile(checkpointer=active_checkpointer, store=store)
