"""LangGraph node functions and conditional routing edges.

Phases implemented:
- Phase 2: Step 1 (Intake) + Step 2 (HITL `interrupt()` + `Command(resume=...)`)
- Phase 3: Step 3 (Search Plan + LLM `@tool` Calling Fetch + Bounded 2-Retry Broadening Loop)

Key LangGraph rule followed for HITL:
    `intake_node` performs the LLM clarity assessment, while `clarify_node` calls
    `interrupt(...)` as its VERY FIRST operation with zero LLM calls before it.
    Because LangGraph re-executes a paused node from line 1 upon `Command(resume=...)`,
    separating these two nodes guarantees `intake_node` is never executed twice.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from talent_scout.config import (
    MAX_SEARCH_RETRIES,
    MIN_ENOUGH_POSTINGS,
    get_llm,
    get_structured_llm,
)
from talent_scout.models import (
    ClarificationDecision,
    ClarificationQA,
    HiringRequest,
    JobPosting,
    RefinedRequestOutput,
    SearchPlan,
)
from talent_scout.prompts import (
    BROADEN_SEARCH_SYSTEM_PROMPT,
    CLARIFICATION_MERGE_SYSTEM_PROMPT,
    FETCH_TOOL_SYSTEM_PROMPT,
    INTAKE_CLARITY_SYSTEM_PROMPT,
    PLAN_SEARCH_SYSTEM_PROMPT,
)
from talent_scout.state import ScoutState
from talent_scout.tools.adzuna import deduplicate_postings, search_adzuna_jobs

# Guardrail cap on tool calls executed inside a single fetch pass (protects API quota)
_MAX_TOOL_CALLS_PER_PASS = 2


def _format_request_for_prompt(req: HiringRequest) -> str:
    return json.dumps(req.model_dump(exclude_none=True), indent=2)


def _format_query_signature(args: dict[str, Any]) -> str:
    country = str(args.get("country", "")).lower()
    what = str(args.get("what", "")).strip()
    where = args.get("where") or "country-wide"
    days = args.get("max_days_old", 30)
    page = args.get("page", 1)
    return f"{country} | what='{what}' | where='{where}' | days={days} | p={page}"


def _normalize_resume_answers(
    questions: list[str], resume_value: Any
) -> list[ClarificationQA]:
    """Accept flexible resume payloads from CLI or Web UI (dict, list, or single string)."""
    if isinstance(resume_value, dict):
        if "answers" in resume_value and isinstance(resume_value["answers"], list):
            raw_list = resume_value["answers"]
            return [
                ClarificationQA(
                    question=q,
                    answer=str(raw_list[i]).strip() if i < len(raw_list) else "",
                )
                for i, q in enumerate(questions)
            ]
        return [
            ClarificationQA(
                question=q,
                answer=str(resume_value.get(q, "")).strip(),
            )
            for q in questions
        ]

    if isinstance(resume_value, list):
        return [
            ClarificationQA(
                question=q,
                answer=str(resume_value[i]).strip() if i < len(resume_value) else "",
            )
            for i, q in enumerate(questions)
        ]

    single_reply = str(resume_value or "").strip()
    if not questions:
        return []
    return [
        ClarificationQA(question=q, answer=single_reply if idx == 0 else "(see combined reply)")
        for idx, q in enumerate(questions)
    ]


# ---------------------------------------------------------------------------
# Step 1 & Step 2: Intake & Human-in-the-Loop Clarification
# ---------------------------------------------------------------------------


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Step 1: Inspect the typed hiring request and decide if clarification is needed."""
    req = state["request"]
    structured_llm = get_structured_llm(ClarificationDecision)

    decision: ClarificationDecision = structured_llm.invoke(
        [
            SystemMessage(content=INTAKE_CLARITY_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Evaluate this hiring request and decide whether it is clear enough "
                    "to search or needs 1-3 clarifying questions:\n\n"
                    f"{_format_request_for_prompt(req)}"
                )
            ),
        ]
    )

    status = (
        "CLEAR (skipping pause)"
        if decision.is_clear
        else f"AMBIGUOUS ({len(decision.questions)} question(s))"
    )
    return {
        "is_request_clear": decision.is_clear,
        "ambiguity_reason": decision.ambiguity_reason,
        "clarifying_questions": decision.questions,
        "run_log": [f"[intake] Request assessed as {status}: {decision.ambiguity_reason}"],
    }


def route_after_intake(state: ScoutState) -> Literal["clarify", "continue"]:
    """Conditional edge #1: pause for user clarification or skip straight to search."""
    if state.get("is_request_clear", False):
        return "continue"
    return "clarify"


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Step 2 (HITL): Pause via `interrupt()`, collect user answers, and refine request."""
    questions = state.get("clarifying_questions", [])
    reason = state.get("ambiguity_reason", "Additional detail needed before searching.")

    # Pause graph execution right here — zero side effects before `interrupt()`!
    resume_value = interrupt(
        {
            "type": "clarification",
            "reason": reason,
            "questions": questions,
        }
    )

    qa_pairs = _normalize_resume_answers(questions, resume_value)
    original_req = state["request"]

    structured_llm = get_structured_llm(RefinedRequestOutput)
    qa_block = "\n".join(
        f"Q{idx}: {qa.question}\nA{idx}: {qa.answer or '(no answer provided)'}"
        for idx, qa in enumerate(qa_pairs, start=1)
    )

    merged: RefinedRequestOutput = structured_llm.invoke(
        [
            SystemMessage(content=CLARIFICATION_MERGE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original hiring request:\n{_format_request_for_prompt(original_req)}\n\n"
                    f"Clarifying Q&A:\n{qa_block}"
                )
            ),
        ]
    )

    log_entry = (
        f"[clarify] Resumed with {len(qa_pairs)} answer(s) -> refined role="
        f"'{merged.refined_request.role}', location='{merged.refined_request.location}'"
    )
    if merged.assumptions_made:
        log_entry += f" ({len(merged.assumptions_made)} assumption(s) logged)"

    return {
        "clarification_qa": qa_pairs,
        "refined_request": merged.refined_request,
        "assumptions": merged.assumptions_made,
        "run_log": [log_entry],
    }


def finalize_intake_node(state: ScoutState) -> dict[str, Any]:
    """Normalize state after intake/clarification so downstream nodes always read `refined_request`."""
    refined = state.get("refined_request") or state["request"]
    qa = state.get("clarification_qa", [])
    return {
        "refined_request": refined,
        "clarification_qa": qa,
        "run_log": [
            f"[finalize_intake] Active target: '{refined.role}' in '{refined.location}'"
        ],
    }


# ---------------------------------------------------------------------------
# Step 3: Search Planning, LLM Tool Calling Fetch & Bounded Broadening Loop
# ---------------------------------------------------------------------------


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3a: Draft an initial structured SearchPlan from the refined hiring request."""
    refined = state.get("refined_request") or state["request"]
    structured_llm = get_structured_llm(SearchPlan)

    plan: SearchPlan = structured_llm.invoke(
        [
            SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Draft an initial Adzuna SearchPlan for this hiring request:\n\n"
                    f"{_format_request_for_prompt(refined)}"
                )
            ),
        ]
    )

    return {
        "search_plan": plan,
        "search_retries": 0,
        "raw_postings_count": 0,
        "postings": [],
        "run_log": [
            f"[plan_search] country={plan.country_code}, titles={plan.title_variants}, "
            f"location={plan.location or 'country-wide'}, max_days_old={plan.max_days_old}"
        ],
    }


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Step 3b: Let the LLM invoke the bound `search_adzuna_jobs` @tool, then deduplicate."""
    plan = state["search_plan"]
    existing_postings: list[JobPosting] = list(state.get("postings") or [])
    raw_so_far: int = int(state.get("raw_postings_count") or 0)
    already_executed: list[str] = list(state.get("executed_queries") or [])

    llm_with_tools = get_llm().bind_tools([search_adzuna_jobs])
    ai_msg = llm_with_tools.invoke(
        [
            SystemMessage(content=FETCH_TOOL_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Current SearchPlan:\n{json.dumps(plan.model_dump(), indent=2)}\n\n"
                    f"Already executed queries:\n{json.dumps(already_executed, indent=2)}\n\n"
                    "Call `search_adzuna_jobs` now."
                )
            ),
        ]
    )

    tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])[:_MAX_TOOL_CALLS_PER_PASS]
    logs: list[str] = []

    # Defensive fallback: if the model omits a tool call, execute the primary plan query cleanly
    if not tool_calls:
        fallback_args = {
            "country": plan.country_code,
            "what": plan.title_variants[0],
            "where": plan.location,
            "max_days_old": plan.max_days_old,
            "page": 1,
            "results_per_page": min(plan.target_postings, 50),
        }
        tool_calls = [{"name": "search_adzuna_jobs", "args": fallback_args}]
        logs.append("[fetch_postings] Model omitted tool_call; executed primary SearchPlan query.")

    newly_fetched: list[JobPosting] = []
    new_queries: list[str] = []
    new_errors: list[str] = []
    raw_added = 0

    for tc in tool_calls:
        tool_name = tc.get("name")
        raw_args = dict(tc.get("args") or {})
        if tool_name != "search_adzuna_jobs":
            logs.append(f"[fetch_postings] Ignored unknown tool call '{tool_name}'.")
            continue

        # Normalize optional None/empty `where` and cap page size safely
        if isinstance(raw_args.get("where"), str) and not raw_args["where"].strip():
            raw_args["where"] = None
        if "results_per_page" in raw_args:
            raw_args["results_per_page"] = min(max(int(raw_args["results_per_page"]), 1), 50)

        sig = _format_query_signature(raw_args)
        new_queries.append(sig)

        try:
            raw_tool_output = search_adzuna_jobs.invoke(raw_args)
            payload = json.loads(raw_tool_output) if isinstance(raw_tool_output, str) else raw_tool_output
        except Exception as exc:
            err_msg = f"Tool invocation failed for ({sig}): {exc}"
            new_errors.append(err_msg)
            logs.append(f"[fetch_postings] ERROR — {err_msg}")
            continue

        if not payload.get("ok"):
            err_msg = str(payload.get("error") or "Unknown Adzuna tool failure.")
            new_errors.append(err_msg)
            logs.append(f"[fetch_postings] API error for ({sig}): {err_msg}")
            continue

        batch_postings = [JobPosting.model_validate(item) for item in payload.get("postings", [])]
        raw_added += len(batch_postings)
        newly_fetched.extend(batch_postings)
        logs.append(
            f"[fetch_postings] Tool call ({sig}) -> returned {len(batch_postings)} "
            f"(Adzuna total={payload.get('total_count', 0)})"
        )

    merged = deduplicate_postings(existing_postings + newly_fetched)
    total_raw = raw_so_far + raw_added
    logs.append(
        f"[fetch_postings] Cumulative raw={total_raw}, unique after dedupe={len(merged)} "
        f"(threshold={MIN_ENOUGH_POSTINGS}, retries={state.get('search_retries', 0)}/{MAX_SEARCH_RETRIES})"
    )

    return {
        "postings": merged,
        "raw_postings_count": total_raw,
        "executed_queries": new_queries,
        "api_errors": new_errors,
        "run_log": logs,
    }


def route_after_fetch(state: ScoutState) -> Literal["broaden", "continue"]:
    """Conditional edge #2: enough postings OR retries exhausted -> continue; else broaden."""
    postings = state.get("postings") or []
    retries = int(state.get("search_retries") or 0)

    if len(postings) >= MIN_ENOUGH_POSTINGS:
        return "continue"
    if retries < MAX_SEARCH_RETRIES:
        return "broaden"
    return "continue"


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3c: Broaden title, date window, and/or geography when too few postings return."""
    refined = state.get("refined_request") or state["request"]
    prev_plan = state["search_plan"]
    next_retry = int(state.get("search_retries") or 0) + 1
    executed = state.get("executed_queries") or []
    current_count = len(state.get("postings") or [])

    structured_llm = get_structured_llm(SearchPlan)
    broadened: SearchPlan = structured_llm.invoke(
        [
            SystemMessage(content=BROADEN_SEARCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Retry attempt: {next_retry} of {MAX_SEARCH_RETRIES}\n"
                    f"Current unique postings found: {current_count} (minimum target: {MIN_ENOUGH_POSTINGS})\n\n"
                    f"Original refined request:\n{_format_request_for_prompt(refined)}\n\n"
                    f"Previous SearchPlan:\n{json.dumps(prev_plan.model_dump(), indent=2)}\n\n"
                    f"Already executed queries:\n{json.dumps(executed, indent=2)}"
                )
            ),
        ]
    )

    return {
        "search_plan": broadened,
        "search_retries": next_retry,
        "run_log": [
            f"[broaden_search] Retry {next_retry}/{MAX_SEARCH_RETRIES} -> "
            f"titles={broadened.title_variants}, location={broadened.location or 'country-wide'}, "
            f"max_days_old={broadened.max_days_old} ({broadened.rationale})"
        ],
    }


def finalize_fetch_node(state: ScoutState) -> dict[str, Any]:
    """Record explicit caveats when search broadening or thin evidence occurred."""
    postings = state.get("postings") or []
    retries = int(state.get("search_retries") or 0)
    plan = state.get("search_plan")
    caveats: list[str] = []

    if retries > 0:
        loc_label = plan.location if (plan and plan.location) else "country-wide"
        caveats.append(
            f"Search was broadened {retries} time(s) to gather more market evidence "
            f"(final scope: {plan.title_variants if plan else []}, {loc_label}, "
            f"last {plan.max_days_old if plan else 30} days)."
        )

    if len(postings) == 0:
        caveats.append(
            "No live job postings matched even after exhausting search retries; "
            "brief contains directional caveats only with no fabricated figures."
        )
    elif len(postings) < MIN_ENOUGH_POSTINGS:
        caveats.append(
            f"Only {len(postings)} unique posting(s) were found after {retries} retry attempt(s) "
            f"(below the {MIN_ENOUGH_POSTINGS}-posting target); findings are directional only."
        )

    return {
        "assumptions": caveats,
        "run_log": [
            f"[finalize_fetch] Proceeding to analysis with {len(postings)} unique posting(s) "
            f"after {retries} search retry/retries."
        ],
    }
