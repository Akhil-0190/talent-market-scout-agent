"""Typed LangGraph state schema for the Talent Market Scout Agent.

Every field is explicitly typed and grouped by lifecycle stage so it can be
explained field-by-field during architecture review and live walkthroughs.

Tier 2 Extension Seam:
    `batch_extractions`, `api_errors`, and `run_log` use `Annotated[list[...], operator.add]`
    reducers so parallel LangGraph `Send` workers (Phase 5A) can append results concurrently
    without changing a single state field.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from talent_scout.models import (
    ClarificationQA,
    HiringRequest,
    JobPosting,
    MarketBrief,
    PostingExtraction,
    SearchPlan,
)


class BatchWorkerInput(TypedDict):
    """Payload passed to each parallel `extract_batch_worker` node via LangGraph `Send`."""

    batch: list[JobPosting]
    batch_index: int
    total_batches: int
    refined_request: HiringRequest
    search_plan: SearchPlan | None


class _ScoutStateRequired(TypedDict):
    """Fields that must be supplied when starting a graph run."""

    request: HiringRequest


class ScoutState(_ScoutStateRequired, total=False):
    """Complete typed state passed through every node of the LangGraph StateGraph."""

    # --- Step 1 & 2: Intake & Human-in-the-Loop Clarification ---
    is_request_clear: bool
    ambiguity_reason: str
    clarifying_questions: list[str]
    clarification_qa: list[ClarificationQA]
    refined_request: HiringRequest

    # --- Step 3: Search Planning, Tool Fetching & Bounded Retry Loop ---
    search_plan: SearchPlan
    search_retries: int                       # Hard-capped at MAX_SEARCH_RETRIES (2)
    executed_queries: Annotated[list[str], operator.add]
    raw_postings_count: int                   # Total postings returned before deduplication
    postings: list[JobPosting]                # Deduplicated, sanitized postings
    api_errors: Annotated[list[str], operator.add]

    # --- Step 4: Batched Semantic Extraction & Deterministic Analytics ---
    batch_extractions: Annotated[list[PostingExtraction], operator.add]
    computed_metrics: dict[str, Any]          # Deterministic counts, salary median/IQR, skill tallies

    # --- Step 5: Final Structured Output ---
    market_brief: MarketBrief
    markdown_brief: str

    # --- Observability & Audit Trail ---
    assumptions: Annotated[list[str], operator.add]
    run_log: Annotated[list[str], operator.add]
