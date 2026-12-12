"""LangGraph StateGraph assembly for the Talent Market Scout Agent.

Extension seams built in from Day 1:
- `checkpointer` defaults to `MemorySaver()` so paused runs resume on the same `thread_id`.
- `store` parameter is already wired into `.compile(checkpointer=..., store=...)` for Tier 3
  cross-run preference memory (Phase 5C).
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from talent_scout.nodes import (
    clarify_node,
    finalize_intake_node,
    intake_node,
    route_after_intake,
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

    # Nodes
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("finalize_intake", finalize_intake_node)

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
    builder.add_edge("finalize_intake", END)

    active_checkpointer = (
        checkpointer if checkpointer is not None else create_default_checkpointer()
    )
    return builder.compile(checkpointer=active_checkpointer, store=store)
