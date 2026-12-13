"""Deterministic market analytics engine (Step 4 — Zero LLM arithmetic).

Why this module exists:
    Joveo's rubric evaluates whether "every number traces back to real postings."
    LLMs are great at semantic extraction (relevance, skill names) and synthesis,
    but unreliable at computing medians, quartiles, percentages, and exact tallies.
    This module computes every numeric metric deterministically in Python from the
    fetched postings + LLM batch extractions so every figure in the Market Brief is
    100% auditable.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import math
import re
from typing import Any

from talent_scout.config import (
    ADZUNA_COUNTRY_CURRENCY,
    COMP_HIGH_MIN_DISCLOSED,
    COMP_HIGH_MIN_DISCLOSURE_RATE,
    COMP_MEDIUM_MIN_DISCLOSED,
    CONFIDENCE_HIGH_MIN_POSTINGS,
    CONFIDENCE_MEDIUM_MIN_POSTINGS,
)
from talent_scout.models import ConfidenceLevel, HiringRequest, JobPosting, PostingExtraction

# Static reference FX rates to USD (used only when normalizing across currencies;
# whenever conversion is applied, an explicit caveat is recorded in Run Notes).
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.59,
    "BRL": 0.17,
    "MXN": 0.050,
    "PLN": 0.25,
    "ZAR": 0.055,
}

# Canonical skill alias map — ensures spelling variants merge even across separate batches.
SKILL_ALIASES: dict[str, str] = {
    # Databases & SQL
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "pg": "PostgreSQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "tsql": "SQL Server",
    "t-sql": "SQL Server",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "amazon redshift": "Amazon Redshift",
    "oracle": "Oracle DB",
    "oracle db": "Oracle DB",
    "redis": "Redis",
    # Languages
    "python": "Python",
    "python3": "Python",
    "py": "Python",
    "r": "R",
    "r programming": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "scala": "Scala",
    # BI, Analytics & Spreadsheets
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ms power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "looker studio": "Looker Studio",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "qlik sense": "Qlik",
    "sas": "SAS",
    "spss": "SPSS",
    "etl": "ETL",
    "elt": "ELT",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    # Data Engineering & ML / AI
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "dbt": "dbt",
    "databricks": "Databricks",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    # Web, Backend & Cloud / DevOps
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "linux": "Linux",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
}

_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize whitespace/casing and merge common spelling variants into a canonical skill."""
    cleaned = _WHITESPACE_RE.sub(" ", raw_skill.strip()).strip(".,;:()[]{}")
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    # Preserve short uppercase acronyms like "API", "BI", "CRM", "ERP", "FPGA"
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    return cleaned


def _percentile(sorted_values: list[float], p: float) -> float:
    """Linear-interpolation percentile (0 <= p <= 100) matching numpy/statistics conventions."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    k = (len(sorted_values) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_values[lo])
    frac = k - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def _detect_and_annualize(amount: float, currency: str) -> tuple[float, str]:
    """Detect non-annual pay periods (hourly, daily, monthly) and normalize to annual.

    Returns:
        (annualized_amount, detected_period) where detected_period is one of
        'hourly', 'daily', 'monthly', or 'annual'.
    """
    curr = currency.upper()
    if curr == "INR":
        # India salaries can legitimately be INR 2.5L - 8L annual, so INR uses INR-calibrated bounds.
        if amount < 3_000:
            return amount * 2_080, "hourly"
        if amount < 15_000:
            return amount * 260, "daily"
        if amount < 120_000:
            return amount * 12, "monthly"
        return amount, "annual"

    # For other currencies, evaluate magnitude in USD-equivalent terms.
    rate_to_usd = FX_TO_USD.get(curr, 1.0)
    usd_equiv = amount * rate_to_usd
    if usd_equiv < 250:
        return amount * 2_080, "hourly"
    if usd_equiv < 1_500:
        return amount * 260, "daily"
    if usd_equiv < 12_000:
        return amount * 12, "monthly"
    return amount, "annual"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    """Convert an amount using static reference FX rates. Returns (converted, was_converted)."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount, False
    if src not in FX_TO_USD or dst not in FX_TO_USD:
        return amount, False
    usd_value = amount * FX_TO_USD[src]
    return usd_value / FX_TO_USD[dst], True


def _resolve_target_currency(
    postings: list[JobPosting], refined_request: HiringRequest, country_code: str | None = None
) -> str:
    """Pick a single consistent output currency for the brief."""
    if refined_request.currency and refined_request.currency.upper() in FX_TO_USD:
        return refined_request.currency.upper()
    if postings:
        most_common = Counter(p.currency.upper() for p in postings if p.currency).most_common(1)
        if most_common:
            return most_common[0][0]
    if country_code and country_code.lower() in ADZUNA_COUNTRY_CURRENCY:
        return ADZUNA_COUNTRY_CURRENCY[country_code.lower()]
    return "USD"


def _parse_iso_utc(timestamp: str | None) -> datetime | None:
    if not timestamp:
        return None
    try:
        cleaned = timestamp.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _compute_confidence(
    *,
    relevant_count: int,
    disclosed_count: int,
    disclosed_share: float,
    postings_with_skills: int,
    top_skill_count: int,
) -> dict[str, ConfidenceLevel]:
    """Apply explicit, justified thresholds from config.py for every dimension."""
    if relevant_count >= CONFIDENCE_HIGH_MIN_POSTINGS:
        demand_conf: ConfidenceLevel = "High"
    elif relevant_count >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        demand_conf = "Medium"
    else:
        demand_conf = "Low"

    if (
        disclosed_count >= COMP_HIGH_MIN_DISCLOSED
        and disclosed_share >= COMP_HIGH_MIN_DISCLOSURE_RATE
    ):
        comp_conf: ConfidenceLevel = "High"
    elif disclosed_count >= COMP_MEDIUM_MIN_DISCLOSED:
        comp_conf = "Medium"
    else:
        comp_conf = "Low"

    # Base skills confidence on postings that actually exposed visible skills in snippets
    # (prevents falsely marking High when Adzuna snippet truncation hides requirements).
    if postings_with_skills >= 20 and top_skill_count >= 5:
        skills_conf: ConfidenceLevel = "High"
    elif postings_with_skills >= CONFIDENCE_MEDIUM_MIN_POSTINGS and top_skill_count >= 2:
        skills_conf = "Medium"
    else:
        skills_conf = "Low"

    return {
        "demand": demand_conf,
        "compensation": comp_conf,
        "skills": skills_conf,
    }


def compute_market_metrics(
    *,
    postings: list[JobPosting],
    extractions: list[PostingExtraction],
    refined_request: HiringRequest,
    raw_postings_count: int,
    country_code: str | None = None,
    reference_now: datetime | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Compute exact, auditable market metrics across Demand, Compensation, and Skills.

    Returns:
        (metrics_dict, normalization_assumptions)
    """
    now = reference_now or datetime.now(timezone.utc)
    assumptions: list[str] = []

    extraction_map: dict[str, PostingExtraction] = {e.posting_id: e for e in extractions}

    # Filter to relevant postings using LLM batch judgments (if an extraction was missed for a posting,
    # retain it conservatively so partial batch errors don't silently wipe data).
    relevant_postings: list[JobPosting] = []
    filtered_out_count = 0
    for p in postings:
        ext = extraction_map.get(p.id)
        if ext is None or ext.is_relevant:
            relevant_postings.append(p)
        else:
            filtered_out_count += 1

    relevant_count = len(relevant_postings)
    target_currency = _resolve_target_currency(relevant_postings or postings, refined_request, country_code)

    # --- 1. Demand, Recency & Top Employers ---
    ages_days: list[float] = []
    last_7d = 0
    last_30d = 0
    older_30d = 0
    unknown_date = 0
    employer_counter: Counter[str] = Counter()

    for p in relevant_postings:
        dt = _parse_iso_utc(p.created)
        if dt is None:
            unknown_date += 1
        else:
            age = max((now - dt).total_seconds() / 86400.0, 0.0)
            ages_days.append(age)
            if age <= 7.0:
                last_7d += 1
            if age <= 30.0:
                last_30d += 1
            else:
                older_30d += 1

        comp_name = p.company.strip()
        if comp_name and comp_name.lower() not in {"unknown", "n/a", "confidential"}:
            employer_counter[comp_name] += 1

    ages_sorted = sorted(ages_days)
    median_age_days = round(_percentile(ages_sorted, 50.0), 1) if ages_sorted else None
    top_employers = [
        {"company": name, "postings": count}
        for name, count in employer_counter.most_common(5)
    ]

    # --- 2. Compensation (Normalized to 1 currency & annual period) ---
    disclosed_annual: list[float] = []
    predicted_annual: list[float] = []
    missing_salary_count = 0
    period_normalizations: Counter[str] = Counter()
    fx_conversions: Counter[str] = Counter()

    for p in relevant_postings:
        has_min = p.salary_min is not None and p.salary_min > 0
        has_max = p.salary_max is not None and p.salary_max > 0
        if not has_min and not has_max:
            missing_salary_count += 1
            continue

        if has_min and has_max:
            raw_mid = (float(p.salary_min) + float(p.salary_max)) / 2.0  # type: ignore[arg-type]
        elif has_min:
            raw_mid = float(p.salary_min)  # type: ignore[arg-type]
        else:
            raw_mid = float(p.salary_max)  # type: ignore[arg-type]

        annual_val, detected_period = _detect_and_annualize(raw_mid, p.currency)
        if detected_period != "annual":
            period_normalizations[detected_period] += 1

        converted_val, did_convert = convert_currency(annual_val, p.currency, target_currency)
        if did_convert:
            fx_conversions[f"{p.currency}->{target_currency}"] += 1

        if p.salary_is_predicted:
            predicted_annual.append(converted_val)
        else:
            disclosed_annual.append(converted_val)

    disclosed_count = len(disclosed_annual)
    predicted_only_count = len(predicted_annual)
    disclosed_share = (disclosed_count / relevant_count) if relevant_count > 0 else 0.0

    disclosed_sorted = sorted(disclosed_annual)
    predicted_sorted = sorted(predicted_annual)

    def _salary_summary(vals: list[float]) -> dict[str, int] | None:
        if not vals:
            return None
        return {
            "min": int(round(vals[0])),
            "q25": int(round(_percentile(vals, 25.0))),
            "median": int(round(_percentile(vals, 50.0))),
            "q75": int(round(_percentile(vals, 75.0))),
            "max": int(round(vals[-1])),
        }

    disclosed_stats = _salary_summary(disclosed_sorted)
    predicted_stats = _salary_summary(predicted_sorted)

    if period_normalizations:
        parts = ", ".join(f"{cnt} {period}" for period, cnt in sorted(period_normalizations.items()))
        assumptions.append(
            f"Normalized non-annual salary figures to annual equivalents ({parts}; "
            "2,080 hrs/yr for hourly, 260 days/yr for daily, 12x for monthly)."
        )
    if fx_conversions:
        pairs = ", ".join(f"{pair} ({cnt})" for pair, cnt in sorted(fx_conversions.items()))
        assumptions.append(
            f"Converted salaries to {target_currency} using static reference FX rates ({pairs})."
        )
    if predicted_only_count > 0:
        assumptions.append(
            f"Excluded {predicted_only_count} Adzuna-predicted salary estimate(s) from employer pay-disclosure "
            "statistics so disclosure share reflects true employer-published pay only."
        )
    if relevant_count > 0 and disclosed_count == 0:
        assumptions.append(
            "Zero relevant postings included employer-disclosed salaries; compensation guidance is "
            "directional only."
        )

    # --- 3. Skills (Strictly counted ONCE per posting, spelling variants merged) ---
    skill_counter: Counter[str] = Counter()
    postings_with_any_skill = 0
    for p in relevant_postings:
        ext = extraction_map.get(p.id)
        if not ext or not ext.skills:
            continue
        canonical_set = {
            canonicalize_skill(s) for s in ext.skills if canonicalize_skill(s)
        }
        if canonical_set:
            postings_with_any_skill += 1
            for skill in canonical_set:
                skill_counter[skill] += 1

    top_skills = [
        {
            "skill": skill,
            "postings": count,
            "share_pct": round((count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0,
        }
        for skill, count in skill_counter.most_common(12)
    ]

    # Note Adzuna snippet truncation transparently whenever postings were analysed
    if relevant_count > 0:
        assumptions.append(
            "Adzuna's public search API returns truncated (~500-character) description snippets; "
            "skill frequencies reflect skills visible in job titles and description previews."
        )

    top_skill_count = top_skills[0]["postings"] if top_skills else 0
    confidence = _compute_confidence(
        relevant_count=relevant_count,
        disclosed_count=disclosed_count,
        disclosed_share=disclosed_share,
        postings_with_skills=postings_with_any_skill,
        top_skill_count=top_skill_count,
    )

    metrics: dict[str, Any] = {
        "demand": {
            "raw_postings_fetched": raw_postings_count,
            "unique_postings_deduped": len(postings),
            "filtered_out_irrelevant": filtered_out_count,
            "relevant_postings": relevant_count,
            "recency": {
                "posted_last_7d": last_7d,
                "posted_last_30d": last_30d,
                "older_than_30d": older_30d,
                "unknown_date": unknown_date,
                "median_age_days": median_age_days,
            },
            "unique_employers": len(employer_counter),
            "top_employers": top_employers,
        },
        "compensation": {
            "currency": target_currency,
            "period": "annual",
            "disclosed_count": disclosed_count,
            "disclosed_share_pct": round(disclosed_share * 100.0, 1),
            "predicted_only_count": predicted_only_count,
            "missing_count": missing_salary_count,
            "disclosed_stats": disclosed_stats,
            "predicted_stats_reference_only": predicted_stats if disclosed_count == 0 else None,
        },
        "skills": {
            "postings_with_extracted_skills": postings_with_any_skill,
            "unique_skills_detected": len(skill_counter),
            "top_skills": top_skills,
        },
        "confidence": confidence,
        "confidence_thresholds": {
            "demand": f"High >= {CONFIDENCE_HIGH_MIN_POSTINGS} relevant postings; "
            f"Medium = {CONFIDENCE_MEDIUM_MIN_POSTINGS}-{CONFIDENCE_HIGH_MIN_POSTINGS - 1}; "
            f"Low < {CONFIDENCE_MEDIUM_MIN_POSTINGS}",
            "compensation": f"High >= {COMP_HIGH_MIN_DISCLOSED} disclosed postings & "
            f">= {int(COMP_HIGH_MIN_DISCLOSURE_RATE * 100)}% disclosure rate; "
            f"Medium >= {COMP_MEDIUM_MIN_DISCLOSED} disclosed; Low < {COMP_MEDIUM_MIN_DISCLOSED}",
            "skills": f"High >= 20 skill-bearing postings & top skill >= 5 mentions; "
            f"Medium >= {CONFIDENCE_MEDIUM_MIN_POSTINGS} skill-bearing postings & top skill >= 2; "
            "Low otherwise",
        },
    }
    return metrics, assumptions
