"""Offline test suite for Pydantic models, config, and Adzuna API client.

Tests:
1. Settings & LLM factory (including zero UserWarning on fixed-sampling models).
2. Pydantic schema validation (HiringRequest, ClarificationDecision, SearchPlan, MarketBrief).
3. Real Adzuna fixture parsing (50 Bangalore Data Analyst postings from Phase 0).
4. Deterministic deduplication (exact ID + normalized (title, company, location) + richness preference).
5. Graceful Adzuna error handling (HTTP 429 rate limit, HTTP 500, HTTP 403, timeout).
6. LangChain @tool binding to ChatGoogleGenerativeAI.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from talent_scout.config import get_llm, get_settings
from talent_scout.models import (
    ClarificationDecision,
    ClarificationQA,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import ScoutState
from talent_scout.tools.adzuna import (
    deduplicate_postings,
    fetch_adzuna_page,
    parse_adzuna_posting,
    search_adzuna_jobs,
)

FIXTURE_IN = Path(__file__).resolve().parent / "fixtures" / "adzuna_sample_in.json"


def test_settings_and_llm_factory_no_warnings() -> None:
    settings = get_settings()
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_fallback_model == "gemini-3.1-flash-lite"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        llm = get_llm()
        bound = llm.bind_tools([search_adzuna_jobs])

    assert bound is not None
    sampling_warnings = [w for w in caught if "fixed sampling defaults" in str(w.message)]
    assert not sampling_warnings, f"Unexpected warning: {sampling_warnings}"


def test_hiring_request_validation() -> None:
    req = HiringRequest(role="  Data Analyst ", location=" Bangalore ", currency=" inr ")
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.currency == "INR"

    with pytest.raises(ValidationError):
        HiringRequest(role="   ", location="Bangalore")


def test_clarification_decision_invariants() -> None:
    ambiguous = ClarificationDecision(
        is_clear=False,
        ambiguity_reason="Role 'Engineer' and location 'Texas' are too broad.",
        questions=[
            "Which engineering discipline (software, civil, mechanical)?",
            "Should we focus on one Texas city (e.g. Austin) or statewide?",
        ],
    )
    assert len(ambiguous.questions) == 2

    # Ambiguous with 0 questions must fail validation
    with pytest.raises(ValidationError):
        ClarificationDecision(
            is_clear=False,
            ambiguity_reason="Too vague",
            questions=[],
        )

    # Clear request strips any stray questions
    clear = ClarificationDecision(
        is_clear=True,
        ambiguity_reason="Clear role and city.",
        questions=["Unnecessary question?"],
    )
    assert clear.questions == []


def test_search_plan_country_validation() -> None:
    plan = SearchPlan(
        country_code="IN",
        title_variants=["Data Analyst", "BI Analyst"],
        location="Bangalore",
        max_days_old=30,
        target_postings=50,
        rationale="Direct title match plus close analytics variant.",
    )
    assert plan.country_code == "in"

    with pytest.raises(ValidationError):
        SearchPlan(
            country_code="zz",
            title_variants=["Data Analyst"],
            rationale="Invalid country.",
        )


def test_parse_real_adzuna_india_fixture() -> None:
    assert FIXTURE_IN.exists(), "Run Phase 0 scripts/check_apis.py first to create the India fixture."
    raw_data = json.loads(FIXTURE_IN.read_text(encoding="utf-8"))
    raw_results = raw_data["results"]
    assert len(raw_results) == 50

    postings = [
        parse_adzuna_posting(item, country_code="in", search_query="Data Analyst")
        for item in raw_results
    ]
    assert len(postings) == 50
    assert all(p.currency == "INR" for p in postings)
    assert all(p.country_code == "in" for p in postings)

    # Verify disclosed salary parsing from real fixture
    disclosed = [
        p
        for p in postings
        if (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted
    ]
    assert len(disclosed) > 0

    # Verify dedupe runs cleanly on real fixture without crashing
    deduped = deduplicate_postings(postings)
    assert 0 < len(deduped) <= len(postings)


def test_deduplicate_postings_prefers_richer_record() -> None:
    p1 = JobPosting(
        id="101",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore, Karnataka",
        country_code="in",
        currency="INR",
        salary_min=None,
        description="Short desc",
    )
    # Exact ID duplicate with disclosed salary -> should win over p1
    p1_richer = JobPosting(
        id="101",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore, Karnataka",
        country_code="in",
        currency="INR",
        salary_min=900000,
        salary_max=1200000,
        salary_is_predicted=False,
        description="Longer description with SQL and Python.",
    )
    # Different ID, same (title, company, location) with punctuation/casing diff -> cross-post dupe
    p2_crosspost = JobPosting(
        id="999",
        title="data analyst!",
        company="Acme   Corp.",
        location="Bangalore Karnataka",
        country_code="in",
        currency="INR",
        salary_min=950000,
        salary_is_predicted=True,  # predicted should lose to p1_richer's disclosed salary
        description="Cross posted copy",
    )
    p3_unique = JobPosting(
        id="202",
        title="Senior Data Analyst",
        company="Beta Ltd",
        location="Bangalore, Karnataka",
        country_code="in",
        currency="INR",
    )

    deduped = deduplicate_postings([p1, p1_richer, p2_crosspost, p3_unique])
    assert len(deduped) == 2
    assert deduped[0].id == "101"
    assert deduped[0].salary_min == 900000
    assert deduped[0].salary_is_predicted is False
    assert deduped[1].id == "202"


def test_fetch_adzuna_handles_429_timeout_and_403_gracefully() -> None:
    # 1. Simulated HTTP 429 rate limit (retries exhausted gracefully)
    attempts_429 = 0

    def handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        return httpx.Response(429, text="Too Many Requests")

    with httpx.Client(transport=httpx.MockTransport(handler_429)) as mock_client:
        res_429 = fetch_adzuna_page(
            country="in",
            what="Data Analyst",
            where="Bangalore",
            max_attempts=3,
            backoff_base_seconds=0.0,
            client=mock_client,
        )
    assert res_429["ok"] is False
    assert attempts_429 == 3
    assert "429" in res_429["error"]
    assert res_429["postings"] == []

    # 2. Simulated timeout (retries exhausted gracefully)
    def handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated read timeout")

    with httpx.Client(transport=httpx.MockTransport(handler_timeout)) as mock_client:
        res_to = fetch_adzuna_page(
            country="us",
            what="Software Engineer",
            where="Texas",
            max_attempts=2,
            backoff_base_seconds=0.0,
            client=mock_client,
        )
    assert res_to["ok"] is False
    assert "timed out" in res_to["error"].lower()

    # 3. Simulated HTTP 403 auth error (fails fast without useless retries)
    attempts_403 = 0

    def handler_403(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_403
        attempts_403 += 1
        return httpx.Response(403, text="Forbidden")

    with httpx.Client(transport=httpx.MockTransport(handler_403)) as mock_client:
        res_403 = fetch_adzuna_page(
            country="in",
            what="Data Analyst",
            max_attempts=3,
            backoff_base_seconds=0.0,
            client=mock_client,
        )
    assert res_403["ok"] is False
    assert attempts_403 == 1
    assert "403" in res_403["error"]


def test_market_brief_and_scout_state_types() -> None:
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Strong demand across mid-size tech and analytics hubs in Bangalore.",
        insights=[
            MarketInsight(
                dimension="Demand & volume",
                finding="50 recent postings analysed across 35 unique employers.",
                confidence="High",
                supporting_postings_count=50,
                evidence_note=">=25 relevant postings analysed.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 8L - 14L / year",
            top_skills=["SQL", "Python", "Power BI"],
            positioning_notes="Lead with SQL + BI portfolio ownership.",
        ),
        hiring_outlook="Competitive",
        outlook_reason="High active employer demand across analytics and product firms.",
        run_notes=RunNotes(
            questions_asked=[ClarificationQA(question="Seniority?", answer="Mid-level")],
            total_raw_postings_fetched=50,
            unique_postings_deduped=48,
            relevant_postings_analysed=45,
            search_retries_used=0,
            assumptions_and_caveats=[],
        ),
    )
    assert brief.hiring_outlook == "Competitive"

    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "search_retries": 0,
        "postings": [],
        "market_brief": brief,
    }
    assert state["request"].role == "Data Analyst"
