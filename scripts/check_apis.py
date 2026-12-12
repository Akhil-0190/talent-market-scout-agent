"""Phase 0 Smoke Test — verifies Adzuna Jobs API and Gemini + LangChain structured output.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\check_apis.py

Quota-smart note:
    Fetches 50 postings in a single Adzuna API call (same 1-call cost as 3 postings)
    and saves the public response JSON to tests/fixtures/adzuna_sample_in.json so
    offline unit tests in later phases burn zero API quota.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "adzuna_sample_in.json"

load_dotenv(REPO_ROOT / ".env")


class LLMHealthCheck(BaseModel):
    """Minimal Pydantic schema to verify LangChain structured output works."""

    ok: bool = Field(description="Always true if the model understood the prompt.")
    model_reply: str = Field(description="A short 1-sentence confirmation message.")


def _get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        raise ValueError(
            f"Missing or placeholder environment variable: {name}. "
            f"Please add your real key to {REPO_ROOT / '.env'}."
        )
    return value


def check_adzuna() -> bool:
    print("\n[1/2] Checking Adzuna Jobs API (1 live call, 50 results)...")
    app_id = _get_required_env("ADZUNA_APP_ID")
    app_key = _get_required_env("ADZUNA_APP_KEY")

    url = "https://api.adzuna.com/v1/api/jobs/in/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": "Data Analyst",
        "where": "Bangalore",
        "results_per_page": 50,
    }

    with httpx.Client(timeout=15.0) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        data = response.json()

    total_count = data.get("count", 0)
    results = data.get("results", [])

    # Sanitize app_id out of Adzuna utm_source URLs before saving public test fixture
    for job in results:
        if isinstance(job.get("redirect_url"), str):
            job["redirect_url"] = job["redirect_url"].replace(app_id, "REDACTED")

    # Save raw public job postings locally for zero-quota offline unit tests
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with_salary = sum(
        1 for j in results if j.get("salary_min") is not None or j.get("salary_max") is not None
    )
    print(
        f"  PASS — HTTP {response.status_code} | Total matches: {total_count} | "
        f"Returned: {len(results)} | With salary: {with_salary}"
    )
    print(f"  Saved offline test fixture -> {FIXTURE_PATH.relative_to(REPO_ROOT)}")
    for idx, job in enumerate(results[:3], start=1):
        title = job.get("title", "N/A")
        company = (job.get("company") or {}).get("display_name", "Unknown")
        sal_min = job.get("salary_min")
        sal_max = job.get("salary_max")
        print(f"    {idx}. {title} @ {company} (salary_min={sal_min}, salary_max={sal_max})")
    return True


def _test_gemini_key(label: str, api_key: str, model_name: str) -> bool:
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
    )
    structured_llm = llm.with_structured_output(LLMHealthCheck)
    result = structured_llm.invoke(
        "Confirm you are reachable and ready for the Talent Market Scout Agent."
    )
    print(f"  PASS [{label}] — Model: {model_name} | ok={result.ok} | reply={result.model_reply}")
    return True


def check_gemini() -> bool:
    print("\n[2/2] Checking Gemini API via LangChain structured output...")
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    primary_key = _get_required_env("GOOGLE_API_KEY")
    backup_key = os.getenv("GOOGLE_API_KEY_BACKUP", "").strip()

    any_passed = False
    for label, key in [("GOOGLE_API_KEY", primary_key), ("GOOGLE_API_KEY_BACKUP", backup_key)]:
        if not key or key.startswith("your_"):
            continue
        try:
            _test_gemini_key(label, key, model_name)
            any_passed = True
        except Exception as exc:
            print(f"  FAIL [{label}] — {type(exc).__name__}: {exc}")

    return any_passed


def main() -> int:
    print("=== Phase 0: API Connectivity Smoke Test ===")
    all_ok = True

    for check_fn in (check_adzuna, check_gemini):
        try:
            ok = check_fn()
            if not ok:
                all_ok = False
        except Exception as exc:
            all_ok = False
            print(f"  FAIL — {type(exc).__name__}: {exc}")

    print("\n=== Summary ===")
    if all_ok:
        print("ALL CHECKS PASSED. You are ready for Phase 1!")
        return 0
    print("ONE OR MORE CHECKS FAILED. Fix the error(s) above and re-run.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
