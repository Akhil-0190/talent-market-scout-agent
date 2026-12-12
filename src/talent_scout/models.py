"""Pydantic data models for the Talent Market Scout Agent.

Every LLM output and external API record flows through these strict schemas —
no regex or free-text parsing of model outputs anywhere in the pipeline.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from talent_scout.config import ADZUNA_COUNTRY_CURRENCY

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]
InsightDimension = Literal["Demand & volume", "Compensation", "Skills", "Market context"]


# ---------------------------------------------------------------------------
# Step 1 & Step 2: Intake & Human-in-the-Loop Clarification
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """Structured hiring request collected at graph intake (Step 1)."""

    role: str = Field(..., min_length=1, description="Target job role or title, e.g. 'Data Analyst'.")
    location: str = Field(
        ..., min_length=1, description="Target hiring location, e.g. 'Bangalore, India' or 'Texas'."
    )
    seniority: str | None = Field(
        default=None, description="Optional seniority level, e.g. 'Junior', 'Mid-level', 'Senior'."
    )
    work_mode: WorkMode | None = Field(
        default=None, description="Optional work arrangement: remote, hybrid, onsite, or any."
    )
    currency: str | None = Field(
        default=None, description="Optional preferred ISO 4217 currency code, e.g. 'INR' or 'USD'."
    )
    raw_notes: str | None = Field(
        default=None, description="Any extra context from the user's original prompt."
    )

    @field_validator("role", "location")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("currency")
    @classmethod
    def _normalize_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None


class ClarificationDecision(BaseModel):
    """LLM judgment on whether the hiring request is clear enough to search (Step 2)."""

    is_clear: bool = Field(
        description="True if role and location are specific enough to run a targeted job search."
    )
    ambiguity_reason: str = Field(
        description="Brief 1-sentence explanation of why the request is clear or what is ambiguous."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )

    @model_validator(mode="after")
    def _validate_questions_match_clarity(self) -> ClarificationDecision:
        cleaned = [q.strip() for q in self.questions if q.strip()]
        if not self.is_clear:
            if not cleaned:
                raise ValueError("Ambiguous requests must include 1-3 clarifying questions.")
            self.questions = cleaned[:3]
        else:
            self.questions = []
        return self


class ClarificationQA(BaseModel):
    """A single clarifying question asked by the agent and the user's answer."""

    question: str
    answer: str


class RefinedRequestOutput(BaseModel):
    """Structured LLM output after merging user's clarifying answers into the hiring request."""

    refined_request: HiringRequest = Field(
        description="Updated hiring request incorporating all specific details from the user's answers."
    )
    assumptions_made: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit assumptions made if any user answer was vague, partial, or skipped "
            "(empty if the user answered clearly)."
        ),
    )


# ---------------------------------------------------------------------------
# Step 3: Search Planning & Normalized Job Postings
# ---------------------------------------------------------------------------


class SearchPlan(BaseModel):
    """Search strategy drafted by the agent (and broadened on retries)."""

    country_code: str = Field(
        description="Two-letter Adzuna country code, e.g. 'in', 'us', 'gb', 'ca', 'au'."
    )
    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1 to 3 realistic job title search queries for Adzuna.",
    )
    location: str | None = Field(
        default=None,
        description="City, metro, or state passed to Adzuna 'where' (None = country-wide search).",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Maximum posting age in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=300,
        description="Target number of postings to gather before analysis.",
    )
    rationale: str = Field(
        description="Short explanation of why these title variants, location, and date window fit."
    )

    @field_validator("country_code")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        code = value.strip().lower()
        if code not in ADZUNA_COUNTRY_CURRENCY:
            supported = ", ".join(sorted(ADZUNA_COUNTRY_CURRENCY))
            raise ValueError(f"Unsupported Adzuna country_code '{code}'. Supported: {supported}")
        return code

    @field_validator("title_variants")
    @classmethod
    def _clean_variants(cls, variants: list[str]) -> list[str]:
        cleaned = [v.strip() for v in variants if v.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty title variant is required.")
        return cleaned[:3]


class JobPosting(BaseModel):
    """Normalized, sanitized job posting fetched from Adzuna."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    country_code: str
    currency: str
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    created: str | None = None
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    description: str = ""
    redirect_url: str | None = None
    search_query_used: str | None = None


# ---------------------------------------------------------------------------
# Step 4: Batched LLM Semantic Extraction
# ---------------------------------------------------------------------------


class PostingExtraction(BaseModel):
    """Per-posting semantic extraction produced by the LLM on a batch of postings."""

    posting_id: str = Field(description="Exact posting id from the input batch.")
    is_relevant: bool = Field(
        description="True if this posting genuinely matches the user's target role/discipline."
    )
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct, canonical skill names explicitly mentioned in this posting "
            "(merge spelling variants such as 'Postgres' -> 'PostgreSQL', 'JS' -> 'JavaScript')."
        ),
    )


class BatchExtraction(BaseModel):
    """Structured LLM output for a single batch of postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Step 5: Final Structured Market Brief
# ---------------------------------------------------------------------------


class MarketInsight(BaseModel):
    """A single evidence-backed finding in the Market Brief."""

    dimension: InsightDimension
    finding: str = Field(description="Specific, client-ready finding citing exact computed figures.")
    confidence: ConfidenceLevel
    supporting_postings_count: int = Field(
        ge=0, description="Exact count of postings backing this insight."
    )
    evidence_note: str = Field(
        description="Brief traceability note explaining why this confidence tag applies."
    )


class MarketRecommendations(BaseModel):
    """Actionable campaign recommendations a CSM can hand directly to a client."""

    suggested_job_title: str
    salary_band: str
    top_skills: list[str] = Field(min_length=1, max_length=8)
    positioning_notes: str = Field(
        description="1-2 practical tips for job ad copy or targeting based on market evidence."
    )


class RunNotes(BaseModel):
    """Audit trail of the run: clarifying Q&A, volumes, retries, and caveats."""

    questions_asked: list[ClarificationQA] = Field(default_factory=list)
    total_raw_postings_fetched: int = Field(ge=0)
    unique_postings_deduped: int = Field(ge=0)
    relevant_postings_analysed: int = Field(ge=0)
    search_retries_used: int = Field(ge=0, le=2)
    assumptions_and_caveats: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured output of the Talent Market Scout Agent (JSON + Markdown)."""

    role: str
    location: str
    summary: str = Field(description="2-3 crisp sentences summarizing the market for this role and location.")
    insights: list[MarketInsight] = Field(min_length=1)
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str = Field(description="One-line evidence-backed reason for the hiring outlook.")
    run_notes: RunNotes
    metrics_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="Deterministic Python metrics used to ground every number in the brief.",
    )
