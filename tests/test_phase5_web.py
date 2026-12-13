"""Phase 5E Offline Web API Verification Suite (0 Gemini calls, 0 Adzuna calls).

Uses FastAPI's TestClient against `web.app.create_app(...)` to verify:
1. GET / serves the HTML UI and GET /api/health returns ok.
2. POST /api/runs handles a clear request end-to-end and returns JSON brief + Markdown.
3. POST /api/runs handles an ambiguous request -> returns status='paused' ->
   POST /api/runs/{thread_id}/resume resumes cleanly on the same thread_id!
4. GET/DELETE /api/preferences/{user_id} exposes LangGraph Store preference memory.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from talent_scout import nodes
from talent_scout.graph import create_default_checkpointer
from talent_scout.memory import PersistentMemoryStore
from talent_scout.models import (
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
from web.app import create_app


def _make_stub_brief() -> MarketBrief:
    return MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Active hiring market across analytics teams.",
        insights=[
            MarketInsight(
                dimension="Demand & volume",
                finding="20 relevant postings found.",
                confidence="Medium",
                supporting_postings_count=20,
                evidence_note="Medium threshold.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="USD 12,000 – 18,000 / year",
            top_skills=["SQL", "Python"],
            positioning_notes="Highlight SQL.",
        ),
        hiring_outlook="Competitive",
        outlook_reason="Steady competition across employers.",
        run_notes=RunNotes(
            total_raw_postings_fetched=0,
            unique_postings_deduped=0,
            relevant_postings_analysed=0,
            search_retries_used=0,
        ),
    )


def _mock_agent_dependencies(monkeypatch, *, ambiguous: bool = False) -> None:
    fake_postings = [
        JobPosting(
            id=f"web-{i}",
            title="Data Analyst" if not ambiguous else "Software Engineer",
            company=f"Company {i}",
            location="Bangalore" if not ambiguous else "Austin, Texas",
            country_code="in" if not ambiguous else "us",
            currency="INR" if not ambiguous else "USD",
            salary_min=1000000 if not ambiguous else 120000,
            salary_max=1400000 if not ambiguous else 150000,
            salary_is_predicted=False,
        ).model_dump()
        for i in range(20)
    ]

    class _FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {
                            "country": "us" if ambiguous else "in",
                            "what": "Software Engineer" if ambiguous else "Data Analyst",
                            "where": "Austin, Texas" if ambiguous else "Bangalore",
                        },
                    }
                ]
            )

    class _FakeTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "country": args["country"],
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 20,
                    "returned_count": 20,
                    "postings": fake_postings,
                    "error": None,
                }
            )

    def fake_structured(schema: type, **kwargs):
        if schema is ClarificationDecision:
            if ambiguous:
                return SimpleNamespace(
                    invoke=lambda _: ClarificationDecision(
                        is_clear=False,
                        ambiguity_reason="Role and state are broad.",
                        questions=["Which engineering discipline?", "Which Texas city?"],
                    )
                )
            return SimpleNamespace(
                invoke=lambda _: ClarificationDecision(
                    is_clear=True, ambiguity_reason="Clear.", questions=[]
                )
            )
        if schema is RefinedRequestOutput:
            return SimpleNamespace(
                invoke=lambda _: RefinedRequestOutput(
                    refined_request=HiringRequest(
                        role="Software Engineer", location="Austin, Texas"
                    ),
                    assumptions_made=[],
                )
            )
        if schema is SearchPlan:
            return SimpleNamespace(
                invoke=lambda _: SearchPlan(
                    country_code="us" if ambiguous else "in",
                    title_variants=["Software Engineer" if ambiguous else "Data Analyst"],
                    location="Austin, Texas" if ambiguous else "Bangalore",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Direct search.",
                )
            )
        if schema is MarketBrief:
            return SimpleNamespace(invoke=lambda _: _make_stub_brief())
        raise AssertionError(schema)

    monkeypatch.setattr(
        nodes,
        "extract_single_batch",
        lambda batch, req, plan=None: [
            PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL", "Python"])
            for p in batch
        ],
    )
    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _FakeLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _FakeTool())


def test_web_health_and_index_page() -> None:
    app = create_app(
        checkpointer=create_default_checkpointer(),
        store=PersistentMemoryStore(persistence_path=None),
    )
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "Talent Market Scout Agent" in res_html.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"


def test_web_clear_run_and_store_preferences(monkeypatch) -> None:
    _mock_agent_dependencies(monkeypatch, ambiguous=False)
    app = create_app(
        checkpointer=create_default_checkpointer(),
        store=PersistentMemoryStore(persistence_path=None),
    )
    client = TestClient(app)

    res = client.post(
        "/api/runs",
        json={
            "role": "Data Analyst",
            "location": "Bangalore, India",
            "currency": "USD",
            "user_id": "web_user_1",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["brief"]["metrics_snapshot"]["compensation"]["currency"] == "USD"
    assert "# Talent Market Brief:" in data["markdown"]

    # Check Store preference persisted for web_user_1
    pref_res = client.get("/api/preferences/web_user_1")
    assert pref_res.json()["preferences"]["currency"] == "USD"

    # Clear preference cleanly
    del_res = client.delete("/api/preferences/web_user_1")
    assert del_res.json()["preferences"] == {}


def test_web_ambiguous_pause_and_resume_flow(monkeypatch) -> None:
    _mock_agent_dependencies(monkeypatch, ambiguous=True)
    app = create_app(
        checkpointer=create_default_checkpointer(),
        store=PersistentMemoryStore(persistence_path=None),
    )
    client = TestClient(app)

    # Start ambiguous run -> must pause via interrupt()
    start_res = client.post(
        "/api/runs",
        json={"role": "Engineer", "location": "Texas", "user_id": "web_user_2"},
    )
    assert start_res.status_code == 200
    paused = start_res.json()
    assert paused["status"] == "paused"
    assert paused["interrupt"]["type"] == "clarification"
    assert len(paused["interrupt"]["questions"]) == 2
    thread_id = paused["thread_id"]

    # Resume on the exact same thread_id
    resume_res = client.post(
        f"/api/runs/{thread_id}/resume",
        json={
            "response": {
                "Which engineering discipline?": "Software Engineer",
                "Which Texas city?": "Austin, Texas",
            }
        },
    )
    assert resume_res.status_code == 200
    completed = resume_res.json()
    assert completed["status"] == "completed"
    assert completed["brief"]["role"] == "Software Engineer"
    assert completed["brief"]["location"] == "Austin, Texas"
    assert len(completed["brief"]["run_notes"]["questions_asked"]) == 2

    # Unknown thread_id returns clean 404
    bad_res = client.post("/api/runs/nonexistent/resume", json={"response": {}})
    assert bad_res.status_code == 404
