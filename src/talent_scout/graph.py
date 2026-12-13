"""LangGraph StateGraph assembly for the Talent Market Scout Agent.

Full graph topology (Tier 1 + Tier 2 Send & 2nd Pause + Tier 3 Store):
    START -> intake                             # Hydrates saved preferences from LangGraph Store
    intake --(route_after_intake)--> clarify | finalize_intake
    clarify -> finalize_intake                  # Saves explicit preferences back to LangGraph Store
    finalize_intake -> plan_search
    plan_search -> [approve_plan?] -> fetch_postings
    fetch_postings --(route_after_fetch)--> broaden_search | finalize_fetch
    broaden_search -> fetch_postings
    finalize_fetch --(fan_out_batches via Send)--> extract_batch_worker (parallel) | compute_metrics
    extract_batch_worker -> compute_metrics
    compute_metrics -> write_brief
    write_brief -> END
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from talent_scout.nodes import (
    approve_plan_node,
    broaden_search_node,
    clarify_node,
    compute_metrics_node,
    extract_batch_worker_node,
    fan_out_batches,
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


def build_graph(
    *,
    checkpointer: Any | None = None,
    store: Any | None = None,
    enable_plan_approval: bool = False,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    # Step 1 & 2: Intake + HITL Clarification (+ LangGraph Store memory)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("finalize_intake", finalize_intake_node)

    # Step 3: Search Plan (+ Optional 2nd Pause) + Tool-Calling Fetch + Bounded Broadening Loop
    builder.add_node("plan_search", plan_search_node)
    if enable_plan_approval:
        builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("finalize_fetch", finalize_fetch_node)

    # Step 4 & 5: Parallel Send Batch Extraction + Deterministic Analytics + Structured Brief
    builder.add_node("extract_batch_worker", extract_batch_worker_node)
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

    if enable_plan_approval:
        builder.add_edge("plan_search", "approve_plan")
        builder.add_edge("approve_plan", "fetch_postings")
    else:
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

    # Parallel fan-out via LangGraph Send API (or skip straight to compute_metrics on 0 postings)
    builder.add_conditional_edges(
        "finalize_fetch",
        fan_out_batches,
        ["extract_batch_worker", "compute_metrics"],
    )
    builder.add_edge("extract_batch_worker", "compute_metrics")
    builder.add_edge("compute_metrics", "write_brief")
    builder.add_edge("write_brief", END)

    active_checkpointer = (
        checkpointer if checkpointer is not None else create_default_checkpointer()
    )
    active_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=active_checkpointer, store=active_store)
