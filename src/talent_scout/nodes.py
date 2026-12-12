"""LangGraph node functions and conditional routing edges.

Phase 2 implements Step 1 (Intake) and Step 2 (Human-in-the-loop `interrupt()`).
Key LangGraph rule followed here:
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

from talent_scout.config import get_structured_llm
from talent_scout.models import (
    ClarificationDecision,
    ClarificationQA,
    HiringRequest,
    RefinedRequestOutput,
)
from talent_scout.prompts import (
    CLARIFICATION_MERGE_SYSTEM_PROMPT,
    INTAKE_CLARITY_SYSTEM_PROMPT,
)
from talent_scout.state import ScoutState


def _format_request_for_prompt(req: HiringRequest) -> str:
    return json.dumps(req.model_dump(exclude_none=True), indent=2)


def _normalize_resume_answers(
    questions: list[str], resume_value: Any
) -> list[ClarificationQA]:
    """Accept flexible resume payloads from CLI or Web UI (dict, list, or single string)."""
    if isinstance(resume_value, dict):
        # Support either {question_text: answer} or {"answers": [...]}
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

    # Single string reply answering all questions together
    single_reply = str(resume_value or "").strip()
    if not questions:
        return []
    return [
        ClarificationQA(question=q, answer=single_reply if idx == 0 else "(see combined reply)")
        for idx, q in enumerate(questions)
    ]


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

    status = "CLEAR (skipping pause)" if decision.is_clear else f"AMBIGUOUS ({len(decision.questions)} question(s))"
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
