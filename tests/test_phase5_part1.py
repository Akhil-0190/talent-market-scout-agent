"""Phase 5 Part 1 Offline Verification Suite (0 Gemini calls, 0 Adzuna calls).

Verifies all four Tier 2 & Tier 3 LangGraph upgrades:
- 5A: Parallel batch analysis via LangGraph `Send` API (240 postings -> 6 parallel workers -> merged).
- 5B: Structured-output retries + automatic fallback to `gemini-3.1-flash-lite` on malformed/failing primary.
- 5C: Long-term memory via LangGraph `Store` (`PersistentMemoryStore`) remembering currency across runs & restarts.
- 5D: Optional 2nd HITL pause (`approve_plan`) allowing user to inspect & edit `SearchPlan` before fetching.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from talent_scout import config as cfg_module
from talent_scout import nodes
from talent_scout.config import BATCH_SIZE
from talent_scout.graph import build_graph, create_default_checkpointer
from talent_scout.memory import PersistentMemoryStore, load_user_preferences
from talent_scout.models import (
    ClarificationDecision,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    PostingExtraction,
    RunNotes,
    SearchPlan,
)


def _dummy_brief() -> MarketBrief:
    return MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Test brief.",
        insights=[
            MarketInsight(
                dimension="Demand & volume",
                finding="Test finding.",
                confidence="High",
                supporting_postings_count=20,
                evidence_note="Test.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="USD 10,000 - 15,000 / year",
            top_skills=["SQL", "Python"],
            positioning_notes="Lead with SQL.",
        ),
        hiring_outlook="Competitive",
        outlook_reason="Active demand.",
        run_notes=RunNotes(
            total_raw_postings_fetched=0,
            unique_postings_deduped=0,
            relevant_postings_analysed=0,
            search_retries_used=0,
        ),
    )


def test_5a_parallel_send_batch_fan_out_over_200_postings(monkeypatch) -> None:
    """240 postings must fan out into 6 parallel Send('extract_batch_worker', ...) executions."""
    postings_240 = [
        JobPosting(
            id=f"send-{i}",
            title=f"Data Analyst {i % 5}",
            company=f"Company {i}",
            location="Bangalore",
            country_code="in",
            currency="INR",
            salary_min=900000,
            salary_max=1200000,
            salary_is_predicted=False,
        ).model_dump()
        for i in range(240)
    ]

    batches_seen: list[int] = []

    def fake_extract_single(batch, refined, plan=None):
        batches_seen.append(len(batch))
        return [
            PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL", "Postgres"])
            for p in batch
        ]

    class _FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore"},
                    }
                ]
            )

    class _Fake240Tool:
        name = "search_adzuna_jobs"

        def invoke(self, args):
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 240,
                    "returned_count": 240,
                    "postings": postings_240,
                    "error": None,
                }
            )

    def fake_structured(schema, **kwargs):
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
                    rationale="Test.",
                )
            )
        if schema is MarketBrief:
            return SimpleNamespace(invoke=lambda _: _dummy_brief())
        raise AssertionError(schema)

    monkeypatch.setattr(nodes, "extract_single_batch", fake_extract_single)
    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _Fake240Tool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        config={"configurable": {"thread_id": "p5a-send-240", "user_id": "u-send"}},
    )

    assert len(batches_seen) == 240 // BATCH_SIZE == 6
    assert all(sz == BATCH_SIZE for sz in batches_seen)
    assert len(res["batch_extractions"]) == 240
    assert res["computed_metrics"]["demand"]["relevant_postings"] == 240
    assert res["computed_metrics"]["skills"]["top_skills"][0]["postings"] == 240
    assert any("[extract_batch 6/6]" in line for line in res["run_log"])


def test_5b_structured_llm_retries_and_falls_back_on_error(monkeypatch) -> None:
    """When primary model fails twice with malformed output, fallback model succeeds seamlessly."""
    primary_attempts = 0
    fallback_attempts = 0

    class _FakePrimaryModel:
        def with_structured_output(self, schema):
            def _fail(_inp):
                nonlocal primary_attempts
                primary_attempts += 1
                raise ValueError("Simulated malformed structured JSON from primary model")

            return RunnableLambda(_fail)

    class _FakeFallbackModel:
        def with_structured_output(self, schema):
            def _succeed(_inp):
                nonlocal fallback_attempts
                fallback_attempts += 1
                return ClarificationDecision(
                    is_clear=True,
                    ambiguity_reason="Fallback model succeeded.",
                    questions=[],
                )

            return RunnableLambda(_succeed)

    def fake_get_llm(*, use_fallback: bool = False):
        return _FakeFallbackModel() if use_fallback else _FakePrimaryModel()

    monkeypatch.setattr(cfg_module, "get_llm", fake_get_llm)

    runnable = cfg_module.get_structured_llm(ClarificationDecision, max_retries=2)
    result = runnable.invoke("test prompt")

    assert primary_attempts == 2  # Retried once on primary before falling back
    assert fallback_attempts == 1
    assert result.is_clear is True
    assert "Fallback" in result.ambiguity_reason


def test_5c_langgraph_store_persists_currency_across_runs_and_restarts(
    monkeypatch, tmp_path: Path
) -> None:
    """Run 1 saves currency=USD to LangGraph Store; Run 2 (new process/store) automatically applies USD."""
    postings_in = [
        JobPosting(
            id=f"mem-{i}",
            title="Data Analyst",
            company=f"Firm {i}",
            location="Bangalore",
            country_code="in",
            currency="INR",
            salary_min=1000000,
            salary_max=1200000,
            salary_is_predicted=False,
        ).model_dump()
        for i in range(18)
    ]

    class _FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore"},
                    }
                ]
            )

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args):
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 18,
                    "returned_count": 18,
                    "postings": postings_in,
                    "error": None,
                }
            )

    def fake_structured(schema, **kwargs):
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
                    rationale="Test.",
                )
            )
        if schema is MarketBrief:
            return SimpleNamespace(invoke=lambda _: _dummy_brief())
        raise AssertionError(schema)

    monkeypatch.setattr(
        nodes,
        "extract_single_batch",
        lambda batch, req, plan=None: [
            PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL"]) for p in batch
        ],
    )
    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())

    mem_file = tmp_path / "store_memory.json"

    # Run 1: user specifies currency=USD -> saved into LangGraph Store
    store_run1 = PersistentMemoryStore(persistence_path=mem_file)
    graph1 = build_graph(checkpointer=create_default_checkpointer(), store=store_run1)
    res1 = graph1.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")},
        config={"configurable": {"thread_id": "run-1", "user_id": "akhil"}},
    )
    assert res1["computed_metrics"]["compensation"]["currency"] == "USD"
    assert load_user_preferences(store_run1, "akhil")["currency"] == "USD"

    # Run 2: simulated fresh process loading the same store file, NO currency passed!
    store_run2 = PersistentMemoryStore(persistence_path=mem_file)
    graph2 = build_graph(checkpointer=create_default_checkpointer(), store=store_run2)
    res2 = graph2.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        config={"configurable": {"thread_id": "run-2", "user_id": "akhil"}},
    )
    assert res2["refined_request"].currency == "USD"
    assert res2["computed_metrics"]["compensation"]["currency"] == "USD"
    assert any("remembered langgraph store preference" in line.lower() for line in res2["run_log"])


def test_5d_second_pause_approve_and_edit_search_plan(monkeypatch) -> None:
    """With enable_plan_approval=True, graph pauses after plan_search and applies user edits."""
    captured_tool_args: list[dict[str, Any]] = []

    class _FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            # Extract updated title from prompt text to verify edited plan reached fetch_postings
            text = str(messages[-1].content)
            chosen_title = "Analytics Engineer" if "Analytics Engineer" in text else "Data Analyst"
            chosen_loc = "Hyderabad" if "Hyderabad" in text else "Bangalore"
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {
                            "country": "in",
                            "what": chosen_title,
                            "where": chosen_loc,
                            "max_days_old": 60,
                        },
                    }
                ]
            )

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args):
            captured_tool_args.append(args)
            batch = [
                JobPosting(
                    id=f"ed-{i}",
                    title=args["what"],
                    company=f"Co {i}",
                    location=args.get("where") or "India",
                    country_code="in",
                    currency="INR",
                ).model_dump()
                for i in range(18)
            ]
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 18,
                    "returned_count": 18,
                    "postings": batch,
                    "error": None,
                }
            )

    def fake_structured(schema, **kwargs):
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
                    rationale="Initial plan.",
                )
            )
        if schema is MarketBrief:
            return SimpleNamespace(invoke=lambda _: _dummy_brief())
        raise AssertionError(schema)

    monkeypatch.setattr(
        nodes,
        "extract_single_batch",
        lambda batch, req, plan=None: [
            PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL"]) for p in batch
        ],
    )
    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())

    graph = build_graph(checkpointer=create_default_checkpointer(), enable_plan_approval=True)
    cfg = {"configurable": {"thread_id": "p5d-approve-plan", "user_id": "u-plan"}}

    # First invoke pauses right after plan_search at approve_plan
    paused = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")}, config=cfg
    )
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "plan_approval"
    assert payload["search_plan"]["title_variants"] == ["Data Analyst"]
    assert captured_tool_args == []  # Zero Adzuna calls made before user approval!

    # Resume with user edits to the SearchPlan
    resumed = graph.invoke(
        Command(
            resume={
                "title_variants": ["Analytics Engineer"],
                "location": "Hyderabad",
                "max_days_old": 60,
            }
        ),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["search_plan"].title_variants == ["Analytics Engineer"]
    assert resumed["search_plan"].location == "Hyderabad"
    assert resumed["search_plan"].max_days_old == 60
    assert captured_tool_args[0]["what"] == "Analytics Engineer"
    assert captured_tool_args[0]["where"] == "Hyderabad"
