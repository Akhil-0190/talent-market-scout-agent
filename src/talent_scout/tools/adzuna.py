"""Adzuna Jobs API wrapper exposed as a LangChain `@tool`, plus deterministic deduplication.

Design choices:
- Pure parsing (`parse_adzuna_posting`) and deduplication (`deduplicate_postings`) functions
  are decoupled from HTTP I/O so they are 100% unit-testable offline with zero API quota.
- `fetch_adzuna_page` handles rate limits (429), transient 5xx errors, and network timeouts
  with bounded exponential backoff and returns a structured result dict instead of crashing.
- `search_adzuna_jobs` is the LangChain `@tool` bound directly to the LLM (`llm.bind_tools`)
  so the model decides how to query the real jobs API.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from talent_scout.config import ADZUNA_COUNTRY_CURRENCY, get_settings
from talent_scout.models import JobPosting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_UTM_SOURCE_RE = re.compile(r"utm_source=[A-Za-z0-9_-]+")


class AdzunaSearchInput(BaseModel):
    """Strict input schema shown to the LLM when calling `search_adzuna_jobs`."""

    country: str = Field(
        description="Two-letter Adzuna country code, e.g. 'in' for India, 'us' for USA, 'gb' for UK."
    )
    what: str = Field(description="Job title or role keywords to search for, e.g. 'Data Analyst'.")
    where: str | None = Field(
        default=None,
        description="Optional city, metro, or state, e.g. 'Bangalore' or 'Austin, Texas'. Omit for country-wide.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Only return postings created within the last N days.",
    )
    page: int = Field(default=1, ge=1, le=10, description="1-indexed results page.")
    results_per_page: int = Field(
        default=50, ge=1, le=50, description="Number of postings per page (max 50)."
    )

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        code = value.strip().lower()
        if code not in ADZUNA_COUNTRY_CURRENCY:
            supported = ", ".join(sorted(ADZUNA_COUNTRY_CURRENCY))
            raise ValueError(f"Unsupported Adzuna country '{code}'. Supported: {supported}")
        return code


def sanitize_redirect_url(url: str | None, app_id: str = "") -> str | None:
    """Remove Adzuna app_id embedded in `utm_source` so credentials never leak into outputs."""
    if not url:
        return None
    cleaned = _UTM_SOURCE_RE.sub("utm_source=REDACTED", url)
    if app_id:
        cleaned = cleaned.replace(app_id, "REDACTED")
    return cleaned


def _parse_bool_flag(value: Any) -> bool:
    """Adzuna encodes `salary_is_predicted` as string '0'/'1' (or bool/int)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _parse_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def parse_adzuna_posting(
    raw: dict[str, Any],
    *,
    country_code: str,
    search_query: str = "",
    app_id_to_redact: str = "",
) -> JobPosting:
    """Convert one raw Adzuna JSON result into a clean, typed `JobPosting`."""
    code = country_code.strip().lower()
    currency = ADZUNA_COUNTRY_CURRENCY.get(code, "USD")

    company_obj = raw.get("company") or {}
    location_obj = raw.get("location") or {}
    category_obj = raw.get("category") or {}

    posting_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "Untitled Role").strip()
    company = str(company_obj.get("display_name") or "Unknown").strip() or "Unknown"
    location = str(location_obj.get("display_name") or "Unknown").strip() or "Unknown"

    return JobPosting(
        id=posting_id or f"fallback-{hash((title, company, location))}",
        title=title,
        company=company,
        location=location,
        country_code=code,
        currency=currency,
        salary_min=_parse_optional_float(raw.get("salary_min")),
        salary_max=_parse_optional_float(raw.get("salary_max")),
        salary_is_predicted=_parse_bool_flag(raw.get("salary_is_predicted")),
        created=raw.get("created"),
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=category_obj.get("label") if isinstance(category_obj, dict) else None,
        description=str(raw.get("description") or "").strip(),
        redirect_url=sanitize_redirect_url(raw.get("redirect_url"), app_id=app_id_to_redact),
        search_query_used=search_query or None,
    )


def _normalize_text(value: str) -> str:
    return _NON_ALNUM_RE.sub(" ", value.lower()).strip()


def _posting_fingerprint(posting: JobPosting) -> tuple[str, str, str]:
    """Fallback dedupe key for identical jobs posted under different Adzuna IDs."""
    return (
        _normalize_text(posting.title),
        _normalize_text(posting.company),
        _normalize_text(posting.location),
    )


def _posting_richness_score(posting: JobPosting) -> tuple[int, int, int]:
    """Higher tuple wins when merging duplicate postings."""
    has_disclosed_salary = int(
        (posting.salary_min is not None or posting.salary_max is not None)
        and not posting.salary_is_predicted
    )
    has_any_salary = int(posting.salary_min is not None or posting.salary_max is not None)
    desc_len = len(posting.description)
    return (has_disclosed_salary, has_any_salary, desc_len)


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deterministically remove duplicates by exact ID and normalized (title, company, location).

    When duplicates collide, retains whichever posting has richer evidence
    (disclosed salary > predicted salary > longer description) while preserving
    first-seen ordering.
    """
    by_id: dict[str, JobPosting] = {}
    id_order: list[str] = []

    for posting in postings:
        if posting.id not in by_id:
            by_id[posting.id] = posting
            id_order.append(posting.id)
        elif _posting_richness_score(posting) > _posting_richness_score(by_id[posting.id]):
            by_id[posting.id] = posting

    by_fp: dict[tuple[str, str, str], JobPosting] = {}
    fp_order: list[tuple[str, str, str]] = []

    for pid in id_order:
        posting = by_id[pid]
        fp = _posting_fingerprint(posting)
        if fp not in by_fp:
            by_fp[fp] = posting
            fp_order.append(fp)
        elif _posting_richness_score(posting) > _posting_richness_score(by_fp[fp]):
            by_fp[fp] = posting

    return [by_fp[fp] for fp in fp_order]


def fetch_adzuna_page(
    *,
    country: str,
    what: str,
    where: str | None = None,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
    max_attempts: int = 3,
    backoff_base_seconds: float = 1.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch one page of job postings from Adzuna with retry/backoff and graceful errors.

    Returns a structured dictionary:
        {
            "ok": bool,
            "country": str,
            "query": str,
            "where": str | None,
            "total_count": int,
            "postings": list[JobPosting],
            "error": str | None,
        }
    """
    settings = get_settings()
    code = country.strip().lower()

    if code not in ADZUNA_COUNTRY_CURRENCY:
        return {
            "ok": False,
            "country": code,
            "query": what,
            "where": where,
            "total_count": 0,
            "postings": [],
            "error": f"Unsupported Adzuna country code '{code}'.",
        }

    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "country": code,
            "query": what,
            "where": where,
            "total_count": 0,
            "postings": [],
            "error": "ADZUNA_APP_ID or ADZUNA_APP_KEY is missing in .env.",
        }

    url = f"{ADZUNA_BASE_URL}/{code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what,
        "max_days_old": max_days_old,
        "results_per_page": min(max(results_per_page, 1), 50),
    }
    if where and where.strip():
        params["where"] = where.strip()

    owns_client = client is None
    http_client = client or httpx.Client(timeout=settings.adzuna_timeout_seconds)
    last_error = "Unknown Adzuna API error."

    try:
        for attempt in range(1, max_attempts + 1):
            try:
                response = http_client.get(url, params=params)
            except httpx.TimeoutException:
                last_error = f"Adzuna API timed out after {settings.adzuna_timeout_seconds}s (attempt {attempt}/{max_attempts})."
            except httpx.HTTPError as exc:
                last_error = f"Adzuna network error: {exc} (attempt {attempt}/{max_attempts})."
            else:
                if response.status_code == 200:
                    payload = response.json()
                    raw_results = payload.get("results") or []
                    postings = [
                        parse_adzuna_posting(
                            item,
                            country_code=code,
                            search_query=what,
                            app_id_to_redact=settings.adzuna_app_id,
                        )
                        for item in raw_results
                    ]
                    return {
                        "ok": True,
                        "country": code,
                        "query": what,
                        "where": where,
                        "total_count": int(payload.get("count") or len(postings)),
                        "postings": postings,
                        "error": None,
                    }

                if response.status_code == 429:
                    last_error = f"Adzuna API rate limit hit (HTTP 429, attempt {attempt}/{max_attempts})."
                elif response.status_code in _RETRYABLE_STATUS_CODES:
                    last_error = f"Adzuna API transient server error (HTTP {response.status_code}, attempt {attempt}/{max_attempts})."
                else:
                    # Non-retryable client error (e.g. 400/401/403/404) -> fail fast gracefully
                    return {
                        "ok": False,
                        "country": code,
                        "query": what,
                        "where": where,
                        "total_count": 0,
                        "postings": [],
                        "error": f"Adzuna API returned HTTP {response.status_code}: {response.text[:200]}",
                    }

            if attempt < max_attempts and backoff_base_seconds > 0:
                time.sleep(backoff_base_seconds * (2 ** (attempt - 1)))

        return {
            "ok": False,
            "country": code,
            "query": what,
            "where": where,
            "total_count": 0,
            "postings": [],
            "error": last_error,
        }
    finally:
        if owns_client:
            http_client.close()


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    country: str,
    what: str,
    where: str | None = None,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> str:
    """Search real public job postings from the Adzuna Jobs API.

    Use this tool to gather active job postings for a given country, role title,
    and optional city/state location. Returns a JSON string with total match count,
    returned postings, and any error message.
    """
    result = fetch_adzuna_page(
        country=country,
        what=what,
        where=where,
        max_days_old=max_days_old,
        page=page,
        results_per_page=results_per_page,
    )
    serializable = {
        "ok": result["ok"],
        "country": result["country"],
        "query": result["query"],
        "where": result["where"],
        "total_count": result["total_count"],
        "returned_count": len(result["postings"]),
        "postings": [p.model_dump() for p in result["postings"]],
        "error": result["error"],
    }
    return json.dumps(serializable)
