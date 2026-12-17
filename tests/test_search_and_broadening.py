"""Offline test suite for search planning, tool calling, and bounded broadening retries.

Verifies:
1. Single-pass tool calling when enough postings (>=15) return immediately (0 retries).
2. Broadening loop succeeds on Retry 1 (1 retry, merges + dedupes across passes).
3. Hard 2-retry cap when a niche role yields too few postings (logs explicit caveat, never loops forever).
4. Graceful continuation when Adzuna returns HTTP 429 error AND fallback when LLM emits no tool_call.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from talent_scout import nodes
from talent_scout.config import MAX_SEARCH_RETRIES
from talent_scout.graph import build_graph, create_default_checkpointer
from talent_scout.models import (
    BatchExtraction,
    ClarificationDecision,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    RunNotes,
    SearchPlan,
)
from talent_scout.tools.adzuna import parse_adzuna_posting

FIXTURE_IN = Path(__file__).resolve().parent / "fixtures" / "adzuna_sample_in.json"


def _stub_phase4(schema: type) -> Any | None:
    if schema is BatchExtraction:
        return SimpleNamespace(invoke=lambda _: BatchExtraction(extractions=[]))
    if schema is MarketBrief:
        return SimpleNamespace(
            invoke=lambda _: MarketBrief(
                role="Stub",
                location="Stub",
                summary="Stub summary.",
                insights=[
                    MarketInsight(
                        dimension="Demand & volume",
                        finding="Stub finding.",
                        confidence="Low",
                        supporting_postings_count=0,
                        evidence_note="Stub.",
                    )
                ],
                recommendations=MarketRecommendations(
                    suggested_job_title="Stub",
                    salary_band="N/A",
                    top_skills=["SQL"],
                    positioning_notes="Stub.",
                ),
                hiring_outlook="Competitive",
                outlook_reason="Stub reason.",
                run_notes=RunNotes(
                    total_raw_postings_fetched=0,
                    unique_postings_deduped=0,
                    relevant_postings_analysed=0,
                    search_retries_used=0,
                ),
            )
        )
    return None


def _make_postings(prefix: str, count: int) -> list[dict[str, Any]]:
    return [
        JobPosting(
            id=f"{prefix}-{i}",
            title=f"Role {prefix} {i}",
            company=f"Company {prefix} {i}",
            location="Bangalore",
            country_code="in",
            currency="INR",
        ).model_dump()
        for i in range(count)
    ]


def test_single_pass_enough_postings_zero_retries(monkeypatch) -> None:
    raw_fixture = json.loads(FIXTURE_IN.read_text(encoding="utf-8"))
    fixture_postings = [
        parse_adzuna_posting(item, country_code="in", search_query="Data Analyst").model_dump()
        for item in raw_fixture["results"]
    ]
    tool_invocations: list[dict[str, Any]] = []

    class _FakeLLM:
        def bind_tools(self, tools: list[Any]) -> _FakeLLM:
            assert len(tools) == 1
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

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            tool_invocations.append(args)
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 635,
                    "returned_count": len(fixture_postings),
                    "postings": fixture_postings,
                    "error": None,
                }
            )

    def fake_structured(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return SimpleNamespace(
                invoke=lambda _: ClarificationDecision(
                    is_clear=True, ambiguity_reason="Clear.", questions=[]
                )
            )
        if schema is SearchPlan:
            return SimpleNamespace(
                invoke=lambda _: SearchPlan(
                    country_code="in",
                    title_variants=["Data Analyst", "BI Analyst"],
                    location="Bangalore",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Direct Bangalore search.",
                )
            )
        p4 = _stub_phase4(schema)
        if p4 is not None:
            return p4
        raise AssertionError(schema)

    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore, India")},
        config={"configurable": {"thread_id": "p3-single-pass"}},
    )

    assert res["search_retries"] == 0
    assert len(tool_invocations) == 1
    assert len(res["postings"]) >= 40
    assert res["raw_postings_count"] == 50
    assert not any(
        "broadened" in a.lower() or "below the" in a.lower()
        for a in res.get("assumptions", [])
    )


def test_broaden_loop_succeeds_on_retry_1(monkeypatch) -> None:
    plan_sequence = [
        SearchPlan(
            country_code="in",
            title_variants=["Niche Analytics Engineer"],
            location="Mysore",
            max_days_old=30,
            target_postings=50,
            rationale="Initial narrow search.",
        ),
        SearchPlan(
            country_code="in",
            title_variants=["Data Engineer"],
            location="Karnataka",
            max_days_old=60,
            target_postings=50,
            rationale="Broadened title & region on retry 1.",
        ),
    ]
    plan_idx = 0
    fetch_idx = 0
    # Pass 0 returns 4 postings (<15), Pass 1 returns 20 postings (total 24 >= 15)
    fetch_batches = [_make_postings("p0", 4), _make_postings("p1", 20)]

    class _FakeLLM:
        def bind_tools(self, tools: list[Any]) -> _FakeLLM:
            return self

        def invoke(self, messages: Any) -> Any:
            idx = min(fetch_idx, len(plan_sequence) - 1)
            plan = plan_sequence[idx]
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {
                            "country": plan.country_code,
                            "what": plan.title_variants[0],
                            "where": plan.location,
                            "max_days_old": plan.max_days_old,
                            "page": 1,
                            "results_per_page": 50,
                        },
                    }
                ]
            )

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            nonlocal fetch_idx
            batch = fetch_batches[fetch_idx]
            fetch_idx += 1
            return json.dumps(
                {
                    "ok": True,
                    "country": args["country"],
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": len(batch),
                    "returned_count": len(batch),
                    "postings": batch,
                    "error": None,
                }
            )

    def fake_structured(schema: type, **kwargs):
        nonlocal plan_idx
        if schema is ClarificationDecision:
            return SimpleNamespace(
                invoke=lambda _: ClarificationDecision(
                    is_clear=True, ambiguity_reason="Clear.", questions=[]
                )
            )
        if schema is SearchPlan:
            current = plan_sequence[plan_idx]
            plan_idx += 1
            return SimpleNamespace(invoke=lambda _: current)
        p4 = _stub_phase4(schema)
        if p4 is not None:
            return p4
        raise AssertionError(schema)

    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Niche Analytics Engineer", location="Mysore, India")},
        config={"configurable": {"thread_id": "p3-retry-1"}},
    )

    assert res["search_retries"] == 1
    assert fetch_idx == 2
    assert len(res["postings"]) == 24
    assert any("broadened 1 time" in a.lower() for a in res["assumptions"])


def test_hard_cap_at_two_retries_logs_thin_evidence_caveat(monkeypatch) -> None:
    fetch_calls = 0

    class _FakeLLM:
        def bind_tools(self, tools: list[Any]) -> _FakeLLM:
            return self

        def invoke(self, messages: Any) -> Any:
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {
                            "country": "in",
                            "what": f"Quantum Cryptographer {fetch_calls}",
                            "where": None,
                            "max_days_old": 90,
                            "page": 1,
                            "results_per_page": 50,
                        },
                    }
                ]
            )

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            nonlocal fetch_calls
            fetch_calls += 1
            batch = _make_postings(f"niche{fetch_calls}", 2)  # Only 2 postings per call -> 6 total (<15)
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 2,
                    "returned_count": 2,
                    "postings": batch,
                    "error": None,
                }
            )

    def fake_structured(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return SimpleNamespace(
                invoke=lambda _: ClarificationDecision(
                    is_clear=True, ambiguity_reason="Clear.", questions=[]
                )
            )
        if schema is SearchPlan:
            return SimpleNamespace(
                invoke=lambda _: SearchPlan(
                    country_code="in",
                    title_variants=["Quantum Cryptographer"],
                    location=None,
                    max_days_old=90,
                    target_postings=50,
                    rationale="Broadened search.",
                )
            )
        p4 = _stub_phase4(schema)
        if p4 is not None:
            return p4
        raise AssertionError(schema)

    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Quantum Cryptographer", location="Mysore, India")},
        config={"configurable": {"thread_id": "p3-max-retries"}},
    )

    # Initial pass + 2 retries = exactly 3 fetch calls and search_retries == 2
    assert res["search_retries"] == MAX_SEARCH_RETRIES
    assert fetch_calls == 1 + MAX_SEARCH_RETRIES
    assert len(res["postings"]) == 6
    assert any("below the" in a.lower() for a in res["assumptions"])


def test_api_failure_and_empty_tool_call_fallback_do_not_crash(monkeypatch) -> None:
    fallback_hits = 0

    class _EmptyToolCallLLM:
        """Simulates an LLM that forgets to emit any tool_calls."""

        def bind_tools(self, tools: list[Any]) -> _EmptyToolCallLLM:
            return self

        def invoke(self, messages: Any) -> Any:
            return SimpleNamespace(tool_calls=[])

    class _FailingTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            nonlocal fallback_hits
            fallback_hits += 1
            return json.dumps(
                {
                    "ok": False,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 0,
                    "returned_count": 0,
                    "postings": [],
                    "error": "Adzuna API rate limit hit (HTTP 429).",
                }
            )

    def fake_structured(schema: type, **kwargs):
        if schema is ClarificationDecision:
            return SimpleNamespace(
                invoke=lambda _: ClarificationDecision(
                    is_clear=True, ambiguity_reason="Clear.", questions=[]
                )
            )
        if schema is SearchPlan:
            return SimpleNamespace(
                invoke=lambda _: SearchPlan(
                    country_code="in",
                    title_variants=["Data Analyst"],
                    location="Bangalore",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Standard search.",
                )
            )
        p4 = _stub_phase4(schema)
        if p4 is not None:
            return p4
        raise AssertionError(schema)

    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _EmptyToolCallLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FailingTool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore, India")},
        config={"configurable": {"thread_id": "p3-api-error"}},
    )

    assert fallback_hits == 3  # 1 initial + 2 retries, all gracefully handled via fallback
    assert res["search_retries"] == MAX_SEARCH_RETRIES
    assert res["postings"] == []
    assert len(res["api_errors"]) == 3
    assert any("no live job postings matched" in a.lower() for a in res["assumptions"])
