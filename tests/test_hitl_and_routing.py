"""Offline test suite for LangGraph routing, checkpointing, and HITL interrupts.

Verifies LangGraph StateGraph routing, MemorySaver checkpointing,
`interrupt()` pause, `Command(resume=...)` resumption on the same thread,
and graceful handling of vague/blank clarifying answers.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from langgraph.types import Command

from talent_scout import nodes
from talent_scout.graph import build_graph, create_default_checkpointer
from talent_scout.models import (
    BatchExtraction,
    ClarificationDecision,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    PostingExtraction,
    RefinedRequestOutput,
    RunNotes,
    SearchPlan,
)


def _stub_phase4_response(schema: type) -> Any | None:
    if schema is BatchExtraction:
        return BatchExtraction(
            extractions=[
                PostingExtraction(posting_id=f"stub-{i}", is_relevant=True, skills=["SQL", "Python"])
                for i in range(20)
            ]
        )
    if schema is MarketBrief:
        return MarketBrief(
            role="Stub Role",
            location="Stub Location",
            summary="Stub summary sentence one. Stub summary sentence two.",
            insights=[
                MarketInsight(
                    dimension="Demand & volume",
                    finding="20 relevant postings analysed.",
                    confidence="Medium",
                    supporting_postings_count=20,
                    evidence_note="Medium threshold (8-24 postings).",
                )
            ],
            recommendations=MarketRecommendations(
                suggested_job_title="Stub Role",
                salary_band="Insufficient disclosed pay data",
                top_skills=["SQL", "Python"],
                positioning_notes="Lead with SQL and Python.",
            ),
            hiring_outlook="Competitive",
            outlook_reason="Steady demand across active employers.",
            run_notes=RunNotes(
                total_raw_postings_fetched=0,
                unique_postings_deduped=0,
                relevant_postings_analysed=0,
                search_retries_used=0,
            ),
        )
    return None


class _StubStructuredLLM:
    """Deterministic runnable replacing `get_structured_llm` in offline tests."""

    def __init__(self, response: Any, call_counter: dict[str, int], key: str) -> None:
        self._response = response
        self._call_counter = call_counter
        self._key = key

    def invoke(self, messages: Any) -> Any:
        self._call_counter[self._key] = self._call_counter.get(self._key, 0) + 1
        return self._response


class _StubToolLLM:
    """Deterministic tool-bound LLM that emits one search_adzuna_jobs call."""

    def bind_tools(self, tools: list[Any]) -> _StubToolLLM:
        return self

    def invoke(self, messages: Any) -> Any:
        return SimpleNamespace(
            tool_calls=[
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "country": "in",
                        "what": "Data Analyst",
                        "where": "Bangalore",
                        "max_days_old": 30,
                        "page": 1,
                        "results_per_page": 50,
                    },
                }
            ]
        )


def _mock_enough_postings_tool(monkeypatch) -> None:
    """Mock downstream Phase 3 fetch so Phase 2 tests stay isolated & offline."""
    fake_postings = [
        JobPosting(
            id=f"stub-{i}",
            title="Data Analyst",
            company=f"Company {i}",
            location="Bangalore",
            country_code="in",
            currency="INR",
        ).model_dump()
        for i in range(20)
    ]

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "country": args.get("country", "in"),
                    "query": args.get("what", ""),
                    "where": args.get("where"),
                    "total_count": 20,
                    "returned_count": len(fake_postings),
                    "postings": fake_postings,
                    "error": None,
                }
            )

    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _StubToolLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())


def test_clear_request_skips_interrupt(monkeypatch) -> None:
    calls: dict[str, int] = {}
    _mock_enough_postings_tool(monkeypatch)

    def fake_get_structured_llm(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return _StubStructuredLLM(
                ClarificationDecision(
                    is_clear=True,
                    ambiguity_reason="Role 'Data Analyst' and city 'Bangalore' are specific.",
                    questions=[],
                ),
                calls,
                "intake",
            )
        if schema is SearchPlan:
            return _StubStructuredLLM(
                SearchPlan(
                    country_code="in",
                    title_variants=["Data Analyst"],
                    location="Bangalore",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Direct Bangalore Data Analyst search.",
                ),
                calls,
                "plan",
            )
        p4 = _stub_phase4_response(schema)
        if p4 is not None:
            return _StubStructuredLLM(p4, calls, schema.__name__)
        raise AssertionError(f"Unexpected schema invoked on clear path: {schema}")

    monkeypatch.setattr(nodes, "get_structured_llm", fake_get_structured_llm)

    graph = build_graph(checkpointer=create_default_checkpointer())
    req = HiringRequest(role="Data Analyst", location="Bangalore, India")
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke({"request": req}, config=config)

    assert "__interrupt__" not in result
    assert result["is_request_clear"] is True
    assert result["refined_request"].role == "Data Analyst"
    assert result["refined_request"].location == "Bangalore, India"
    assert result["clarification_qa"] == []
    assert calls["intake"] == 1


def test_ambiguous_request_pauses_and_resumes_without_rerunning_intake(monkeypatch) -> None:
    calls: dict[str, int] = {}
    _mock_enough_postings_tool(monkeypatch)
    questions = [
        "Which engineering discipline (e.g. Software, Civil, Mechanical)?",
        "Should we focus on one Texas metro (e.g. Austin, Dallas) or statewide?",
    ]

    def fake_get_structured_llm(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return _StubStructuredLLM(
                ClarificationDecision(
                    is_clear=False,
                    ambiguity_reason="Both 'Engineer' and 'Texas' are overly broad.",
                    questions=questions,
                ),
                calls,
                "intake",
            )
        if schema is RefinedRequestOutput:
            return _StubStructuredLLM(
                RefinedRequestOutput(
                    refined_request=HiringRequest(
                        role="Software Engineer",
                        location="Austin, Texas",
                        seniority="Mid-level",
                    ),
                    assumptions_made=[],
                ),
                calls,
                "merge",
            )
        if schema is SearchPlan:
            return _StubStructuredLLM(
                SearchPlan(
                    country_code="us",
                    title_variants=["Software Engineer"],
                    location="Austin, Texas",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Direct Austin SWE search.",
                ),
                calls,
                "plan",
            )
        p4 = _stub_phase4_response(schema)
        if p4 is not None:
            return _StubStructuredLLM(p4, calls, schema.__name__)
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(nodes, "get_structured_llm", fake_get_structured_llm)

    graph = build_graph(checkpointer=create_default_checkpointer())
    req = HiringRequest(role="Engineer", location="Texas")
    config = {"configurable": {"thread_id": "test-ambiguous-1"}}

    # First invoke must pause at clarify_node via interrupt()
    paused = graph.invoke({"request": req}, config=config)
    assert "__interrupt__" in paused
    interrupt_val = paused["__interrupt__"][0].value
    assert interrupt_val["type"] == "clarification"
    assert interrupt_val["questions"] == questions
    assert calls["intake"] == 1
    assert calls.get("merge", 0) == 0

    # Resume on the exact same thread_id with Command(resume=...)
    answers = {
        questions[0]: "Software Engineer, mid-level",
        questions[1]: "Austin, Texas",
    }
    resumed = graph.invoke(Command(resume=answers), config=config)

    assert "__interrupt__" not in resumed
    # Critical check: intake_node must NOT have re-run on resume!
    assert calls["intake"] == 1
    assert calls["merge"] == 1
    assert resumed["refined_request"].role == "Software Engineer"
    assert resumed["refined_request"].location == "Austin, Texas"
    assert len(resumed["clarification_qa"]) == 2
    assert resumed["clarification_qa"][0].answer == "Software Engineer, mid-level"


def test_vague_answer_records_assumptions_and_does_not_loop(monkeypatch) -> None:
    calls: dict[str, int] = {}
    _mock_enough_postings_tool(monkeypatch)
    questions = ["Which engineering discipline?", "Which city in Texas?"]

    def fake_get_structured_llm(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return _StubStructuredLLM(
                ClarificationDecision(
                    is_clear=False,
                    ambiguity_reason="Role and state are broad.",
                    questions=questions,
                ),
                calls,
                "intake",
            )
        if schema is RefinedRequestOutput:
            return _StubStructuredLLM(
                RefinedRequestOutput(
                    refined_request=HiringRequest(
                        role="Software Engineer",
                        location="Texas, USA",
                    ),
                    assumptions_made=[
                        "Defaulted discipline to Software Engineer because user answer was open-ended.",
                        "Kept statewide Texas scope since no single metro was specified.",
                    ],
                ),
                calls,
                "merge",
            )
        if schema is SearchPlan:
            return _StubStructuredLLM(
                SearchPlan(
                    country_code="us",
                    title_variants=["Software Engineer"],
                    location="Texas",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Statewide Texas SWE search.",
                ),
                calls,
                "plan",
            )
        p4 = _stub_phase4_response(schema)
        if p4 is not None:
            return _StubStructuredLLM(p4, calls, schema.__name__)
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(nodes, "get_structured_llm", fake_get_structured_llm)

    graph = build_graph(checkpointer=create_default_checkpointer())
    config = {"configurable": {"thread_id": "test-vague-1"}}

    paused = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas")}, config=config
    )
    assert "__interrupt__" in paused

    # User gives a vague free-text reply
    resumed = graph.invoke(Command(resume="not sure, whatever is standard"), config=config)

    assert "__interrupt__" not in resumed
    assert len(resumed["assumptions"]) >= 2
    assert resumed["refined_request"].role == "Software Engineer"
    assert len(resumed["clarification_qa"]) == 2
