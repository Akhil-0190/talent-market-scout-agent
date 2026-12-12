"""Optional 1-call live US Adzuna @tool test for Phase 1 Verification Gate.

Calls the LangChain `@tool` (`search_adzuna_jobs`) directly for Software Engineer in Texas,
verifies deduplication, prints a concise summary, and saves a sanitized US fixture to
`tests/fixtures/adzuna_sample_us.json` so Phases 2-4 have both India & US offline fixtures!

Run from repo root:
    .venv\\Scripts\\python.exe scripts\\test_phase1_live_us.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from talent_scout.models import JobPosting  # noqa: E402
from talent_scout.tools.adzuna import deduplicate_postings, search_adzuna_jobs  # noqa: E402

FIXTURE_US = REPO_ROOT / "tests" / "fixtures" / "adzuna_sample_us.json"


def main() -> int:
    print("=== Phase 1 Live @tool Check: Software Engineer in Texas (US) ===")
    raw_json = search_adzuna_jobs.invoke(
        {
            "country": "us",
            "what": "Software Engineer",
            "where": "Texas",
            "max_days_old": 30,
            "page": 1,
            "results_per_page": 50,
        }
    )
    payload = json.loads(raw_json)

    if not payload.get("ok"):
        print(f"FAIL — {payload.get('error')}")
        return 1

    postings = [JobPosting.model_validate(item) for item in payload["postings"]]
    deduped = deduplicate_postings(postings)
    disclosed = [
        p
        for p in deduped
        if (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted
    ]
    predicted = [
        p
        for p in deduped
        if (p.salary_min is not None or p.salary_max is not None) and p.salary_is_predicted
    ]

    FIXTURE_US.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_US.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"PASS — Total Adzuna matches: {payload['total_count']} | "
        f"Raw returned: {len(postings)} | After dedupe: {len(deduped)}"
    )
    print(f"Salary breakdown — Employer-disclosed: {len(disclosed)} | Adzuna-predicted: {len(predicted)}")
    print(f"Saved sanitized US fixture -> {FIXTURE_US.relative_to(REPO_ROOT)}")
    for idx, p in enumerate(deduped[:3], start=1):
        print(
            f"  {idx}. {p.title} @ {p.company} ({p.location}) "
            f"[{p.currency} {p.salary_min}-{p.salary_max}, predicted={p.salary_is_predicted}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
