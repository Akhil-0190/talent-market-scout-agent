"""Offline test suite for batched extraction, deterministic analytics, and MarketBrief generation.

Verifies extraction, metrics, rendering, and edge-case guarantees:
1. Skill variant merging ('Postgres'/'PostgreSQL'/'psql', 'PowerBI'/'Power BI') & strictly 1 count/posting.
2. Salary normalization: hourly, monthly, annual, missing, Adzuna-predicted exclusion, INR bounds, and FX conversion.
3. Exact Q25 / Median / Q75 (middle 50%) & pay disclosure share %.
4. >200 postings batching (240 synthetic postings -> 6 batches of 40) without context overflow or crash.
5. 0-postings niche edge case -> clean Low-confidence MarketBrief + Markdown with zero divide-by-zero.
6. Real 50-posting India fixture analytics + Markdown/JSON artifact saving.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from talent_scout import nodes
from talent_scout.analytics import canonicalize_skill, compute_market_metrics
from talent_scout.config import BATCH_SIZE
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
    RunNotes,
    SearchPlan,
)
from talent_scout.renderer import render_markdown, save_brief_artifacts
from talent_scout.tools.adzuna import parse_adzuna_posting

FIXTURE_IN = Path(__file__).resolve().parent / "fixtures" / "adzuna_sample_in.json"


def test_skill_canonicalization_and_one_count_per_posting() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    assert canonicalize_skill("psql") == "PostgreSQL"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("MS Excel") == "Excel"

    postings = [
        JobPosting(
            id="p1", title="Data Analyst", company="A", location="Austin", country_code="us", currency="USD"
        ),
        JobPosting(
            id="p2", title="Data Analyst", company="B", location="Austin", country_code="us", currency="USD"
        ),
    ]
    # p1 mentions three variants of PostgreSQL -> must count ONLY ONCE for p1!
    extractions = [
        PostingExtraction(
            posting_id="p1",
            is_relevant=True,
            skills=["Postgres", "PostgreSQL", "psql", "Python", "py"],
        ),
        PostingExtraction(
            posting_id="p2",
            is_relevant=True,
            skills=["postgresql", "PowerBI", "Power BI"],
        ),
    ]

    metrics, _ = compute_market_metrics(
        postings=postings,
        extractions=extractions,
        refined_request=HiringRequest(role="Data Analyst", location="Austin, TX"),
        raw_postings_count=2,
        country_code="us",
    )

    skills_by_name = {s["skill"]: s for s in metrics["skills"]["top_skills"]}
    assert skills_by_name["PostgreSQL"]["postings"] == 2
    assert skills_by_name["PostgreSQL"]["share_pct"] == 100.0
    assert skills_by_name["Python"]["postings"] == 1
    assert skills_by_name["Power BI"]["postings"] == 1


def test_salary_normalization_hourly_monthly_predicted_and_iqr() -> None:
    ref_now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    postings = [
        # Disclosed hourly ($50/hr -> $104,000/yr)
        JobPosting(
            id="1", title="SE", company="Acme", location="TX", country_code="us", currency="USD",
            salary_min=50, salary_max=50, salary_is_predicted=False, created="2026-12-10T00:00:00Z",
        ),
        # Disclosed monthly ($7,000/mo -> $84,000/yr)
        JobPosting(
            id="2", title="SE", company="Acme", location="TX", country_code="us", currency="USD",
            salary_min=7000, salary_max=7000, salary_is_predicted=False, created="2026-12-01T00:00:00Z",
        ),
        # Disclosed annual ($120,000 - $140,000 -> midpoint $130,000/yr)
        JobPosting(
            id="3", title="SE", company="Beta", location="TX", country_code="us", currency="USD",
            salary_min=120000, salary_max=140000, salary_is_predicted=False, created="2026-10-01T00:00:00Z",
        ),
        # Adzuna-predicted (must NOT inflate disclosed pay stats!)
        JobPosting(
            id="4", title="SE", company="Gamma", location="TX", country_code="us", currency="USD",
            salary_min=90000, salary_max=90000, salary_is_predicted=True, created="2026-12-12T00:00:00Z",
        ),
        # Missing salary
        JobPosting(
            id="5", title="SE", company="Delta", location="TX", country_code="us", currency="USD",
            salary_min=None, salary_max=None, salary_is_predicted=False, created="2026-12-12T00:00:00Z",
        ),
    ]
    extractions = [PostingExtraction(posting_id=p.id, is_relevant=True, skills=["Python"]) for p in postings]

    metrics, assumptions = compute_market_metrics(
        postings=postings,
        extractions=extractions,
        refined_request=HiringRequest(role="Software Engineer", location="Texas"),
        raw_postings_count=5,
        country_code="us",
        reference_now=ref_now,
    )

    comp = metrics["compensation"]
    assert comp["currency"] == "USD"
    assert comp["period"] == "annual"
    assert comp["disclosed_count"] == 3
    assert comp["predicted_only_count"] == 1
    assert comp["missing_count"] == 1
    assert comp["disclosed_share_pct"] == 60.0

    # Sorted disclosed annual midpoints: [84000, 104000, 130000]
    stats = comp["disclosed_stats"]
    assert stats["min"] == 84000
    assert stats["q25"] == 94000
    assert stats["median"] == 104000
    assert stats["q75"] == 117000
    assert stats["max"] == 130000

    # Verify recency buckets & top employer
    assert metrics["demand"]["recency"]["posted_last_7d"] == 3
    assert metrics["demand"]["recency"]["older_than_30d"] == 1
    assert metrics["demand"]["top_employers"][0] == {"company": "Acme", "postings": 2}
    assert any("normalized non-annual" in a.lower() for a in assumptions)
    assert any("excluded 1 adzuna-predicted" in a.lower() for a in assumptions)


def test_inr_annual_salaries_not_misclassified_and_fx_conversion() -> None:
    postings = [
        # INR 8,00,000 is annual (NOT monthly!)
        JobPosting(
            id="in1", title="Data Analyst", company="Rentomojo", location="Bangalore",
            country_code="in", currency="INR", salary_min=800000, salary_max=1000000,
        ),
        # INR 50,000 is monthly -> should annualize to 600,000
        JobPosting(
            id="in2", title="Data Analyst", company="Startup", location="Bangalore",
            country_code="in", currency="INR", salary_min=50000, salary_max=50000,
        ),
    ]
    extractions = [PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL"]) for p in postings]

    # Native INR
    metrics_inr, _ = compute_market_metrics(
        postings=postings,
        extractions=extractions,
        refined_request=HiringRequest(role="Data Analyst", location="Bangalore"),
        raw_postings_count=2,
        country_code="in",
    )
    assert metrics_inr["compensation"]["currency"] == "INR"
    # Sorted: [600000, 900000] -> median 750000
    assert metrics_inr["compensation"]["disclosed_stats"]["median"] == 750000

    # Explicit target currency conversion INR -> USD
    metrics_usd, assumptions_usd = compute_market_metrics(
        postings=postings,
        extractions=extractions,
        refined_request=HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
        raw_postings_count=2,
        country_code="in",
    )
    assert metrics_usd["compensation"]["currency"] == "USD"
    assert metrics_usd["compensation"]["disclosed_stats"]["median"] < 20000
    assert any("converted salaries to usd" in a.lower() for a in assumptions_usd)


def test_over_200_postings_batches_cleanly(monkeypatch) -> None:
    # Edge case: 240 postings (> 200) must split into 6 batches of 40!
    postings_240 = [
        JobPosting(
            id=f"big-{i}",
            title="Data Analyst",
            company=f"Company {i % 10}",
            location="Bangalore",
            country_code="in",
            currency="INR",
            salary_min=800000 + (i % 5) * 100000,
            salary_max=1000000 + (i % 5) * 100000,
            salary_is_predicted=False,
        )
        for i in range(240)
    ]
    batch_sizes_seen: list[int] = []

    def fake_extract_single(batch, refined_req, plan=None):
        batch_sizes_seen.append(len(batch))
        return [
            PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL", "Postgres"])
            for p in batch
        ]

    monkeypatch.setattr(nodes, "extract_single_batch", fake_extract_single)

    result = nodes.extract_batches_node(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "refined_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "postings": postings_240,
        }
    )

    expected_batches = 240 // BATCH_SIZE
    assert len(batch_sizes_seen) == expected_batches
    assert all(sz == BATCH_SIZE for sz in batch_sizes_seen)
    assert len(result["batch_extractions"]) == 240


def test_zero_postings_edge_case_end_to_end(monkeypatch, tmp_path: Path) -> None:
    class _EmptyToolLLM:
        def bind_tools(self, tools: list[Any]) -> _EmptyToolLLM:
            return self

        def invoke(self, messages: Any) -> Any:
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"country": "in", "what": "Unicorn Role", "where": "TinyTown"},
                    }
                ]
            )

    class _ZeroTool:
        name = "search_adzuna_jobs"

        def invoke(self, args: dict[str, Any]) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "country": "in",
                    "query": args["what"],
                    "where": args.get("where"),
                    "total_count": 0,
                    "returned_count": 0,
                    "postings": [],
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
                    title_variants=["Unicorn Role"],
                    location="TinyTown",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Test search.",
                )
            )
        if schema is MarketBrief:
            return SimpleNamespace(
                invoke=lambda _: MarketBrief(
                    role="Unicorn Role",
                    location="TinyTown",
                    summary="No active job postings were found after two search broadenings.",
                    insights=[
                        MarketInsight(
                            dimension="Demand & volume",
                            finding="0 matching postings found across initial and broadened queries.",
                            confidence="Low",
                            supporting_postings_count=0,
                            evidence_note="Below 8-posting medium threshold.",
                        )
                    ],
                    recommendations=MarketRecommendations(
                        suggested_job_title="Unicorn Role",
                        salary_band="Insufficient disclosed pay data — benchmark internally",
                        top_skills=["Domain Expertise"],
                        positioning_notes="Consider broadening geography or remote eligibility.",
                    ),
                    hiring_outlook="Hard to fill",
                    outlook_reason="Zero active benchmark postings indicate a highly niche talent pool.",
                    run_notes=RunNotes(
                        total_raw_postings_fetched=999,  # Should be overwritten by audit guardrail!
                        unique_postings_deduped=999,
                        relevant_postings_analysed=999,
                        search_retries_used=0,
                    ),
                )
            )
        raise AssertionError(f"Unexpected schema on 0-postings path: {schema}")

    monkeypatch.setattr(nodes, "get_structured_llm", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda **kwargs: _EmptyToolLLM())
    monkeypatch.setattr(nodes, "search_adzuna_jobs", _ZeroTool())

    graph = build_graph(checkpointer=create_default_checkpointer())
    res = graph.invoke(
        {"request": HiringRequest(role="Unicorn Role", location="TinyTown")},
        config={"configurable": {"thread_id": "p4-zero-postings"}},
    )

    brief: MarketBrief = res["market_brief"]
    # Verify hard audit guardrail overwrote hallucinated run_notes numbers!
    assert brief.run_notes.total_raw_postings_fetched == 0
    assert brief.run_notes.unique_postings_deduped == 0
    assert brief.run_notes.relevant_postings_analysed == 0
    assert brief.run_notes.search_retries_used == 2
    assert brief.metrics_snapshot["confidence"] == {
        "demand": "Low",
        "compensation": "Low",
        "skills": "Low",
    }

    md = res["markdown_brief"]
    assert "# Talent Market Brief: Unicorn Role — TinyTown" in md
    assert "Hard to fill" in md

    json_path, md_path = save_brief_artifacts(brief, md, tmp_path)
    assert json_path.exists() and md_path.exists()
    reloaded = MarketBrief.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.role == "Unicorn Role"


def test_real_india_fixture_metrics_and_markdown_render() -> None:
    raw = json.loads(FIXTURE_IN.read_text(encoding="utf-8"))
    postings = [
        parse_adzuna_posting(item, country_code="in", search_query="Data Analyst")
        for item in raw["results"]
    ]
    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            skills=["SQL", "Python"] if "sql" in p.description.lower() else ["Excel"],
        )
        for p in postings
    ]

    metrics, _ = compute_market_metrics(
        postings=postings,
        extractions=extractions,
        refined_request=HiringRequest(role="Data Analyst", location="Bangalore, India"),
        raw_postings_count=len(postings),
        country_code="in",
    )
    assert metrics["demand"]["relevant_postings"] == 50
    assert metrics["confidence"]["demand"] == "High"
    assert metrics["compensation"]["disclosed_count"] > 0
    assert metrics["compensation"]["disclosed_stats"]["median"] > 0

    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore, India",
        summary="Strong demand across analytics teams in Bangalore.",
        insights=[
            MarketInsight(
                dimension="Demand & volume",
                finding="50 relevant postings analysed.",
                confidence="High",
                supporting_postings_count=50,
                evidence_note=">=25 postings.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000 - 1,400,000 / year",
            top_skills=["SQL", "Python", "Excel"],
            positioning_notes="Lead with SQL and Python.",
        ),
        hiring_outlook="Competitive",
        outlook_reason="High active employer volume across Bangalore tech firms.",
        run_notes=RunNotes(
            total_raw_postings_fetched=50,
            unique_postings_deduped=50,
            relevant_postings_analysed=50,
            search_retries_used=0,
        ),
        metrics_snapshot=metrics,
    )
    md = render_markdown(brief)
    assert "## Evidence Snapshot" in md
    assert "INR" in md
