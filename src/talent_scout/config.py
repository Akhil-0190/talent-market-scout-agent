"""Application configuration, model factory, and domain constants.

Centralizing settings and LLM construction here creates a clean extension seam:
- Phase 1-4 use `get_llm()` and `get_structured_llm()` directly.
- Phase 5B (retries / fallback model) upgrades `get_structured_llm()` in one place
  without touching any graph node.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE = REPO_ROOT / ".env"

# Official Adzuna API country codes mapped to their native ISO 4217 salary currency.
ADZUNA_COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "at": "EUR",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "za": "ZAR",
}

# Models whose Gemini API endpoint enforces fixed sampling defaults (passing temperature emits warnings).
FIXED_SAMPLING_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    }
)

# ---------------------------------------------------------------------------
# Justified Confidence Tag Thresholds (used in Phase 4 analytics & write-up)
# ---------------------------------------------------------------------------
# Demand & Skills insights:
CONFIDENCE_HIGH_MIN_POSTINGS = 25      # >= 25 relevant postings -> High
CONFIDENCE_MEDIUM_MIN_POSTINGS = 8     # 8-24 relevant postings  -> Medium; < 8 -> Low

# Compensation insights (stricter, since many postings omit pay):
COMP_HIGH_MIN_DISCLOSED = 15           # >= 15 disclosed-salary postings AND >= 25% disclosure rate
COMP_HIGH_MIN_DISCLOSURE_RATE = 0.25
COMP_MEDIUM_MIN_DISCLOSED = 5          # 5-14 disclosed-salary postings -> Medium; < 5 -> Low

# Search loop guardrails (explicitly required by assessment spec):
MIN_ENOUGH_POSTINGS = 15               # Below this threshold, broaden search & retry
MAX_SEARCH_RETRIES = 2                 # Hard cap: at most 2 broaden-and-retry loops
BATCH_SIZE = 40                        # Postings per LLM extraction batch (safe well past >200 postings)


class Settings(BaseSettings):
    """Typed environment settings loaded from `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-3.1-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )

    adzuna_app_id: str = Field(default="", alias="ADZUNA_APP_ID")
    adzuna_app_key: str = Field(default="", alias="ADZUNA_APP_KEY")
    adzuna_timeout_seconds: float = Field(default=15.0, alias="ADZUNA_TIMEOUT_SECONDS")
    adzuna_results_per_page: int = Field(default=50, alias="ADZUNA_RESULTS_PER_PAGE")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def get_llm(*, use_fallback: bool = False) -> ChatGoogleGenerativeAI:
    """Build the configured Gemini chat model via LangChain.

    Omits `temperature` for fixed-sampling models (like `gemini-3.5-flash-lite`)
    so LangChain emits zero deprecation/sampling warnings.
    """
    settings = get_settings()
    if not settings.google_api_key or settings.google_api_key.startswith("your_"):
        raise ValueError("GOOGLE_API_KEY is missing or still a placeholder in .env")

    model_name = settings.gemini_fallback_model if use_fallback else settings.gemini_model
    kwargs: dict = {
        "model": model_name,
        "google_api_key": settings.google_api_key,
    }
    if model_name not in FIXED_SAMPLING_MODELS:
        kwargs["temperature"] = 0.0

    return ChatGoogleGenerativeAI(**kwargs)


T = TypeVar("T", bound=BaseModel)


def get_structured_llm(
    schema: type[T], *, use_fallback: bool = False, max_retries: int = 2
):
    """Return a runnable bound to a strict Pydantic output schema with retries & fallback.

    Phase 5B resilience strategy:
    1. Wraps the primary structured runnable (`gemini-3.5-flash-lite`) with `.with_retry()`
       so transient API hiccups or occasional malformed JSON outputs retry automatically.
    2. Chains `.with_fallbacks([fallback_structured])` using `gemini-3.1-flash-lite`
       (independent 500 RPD quota) if the primary model still fails or returns invalid schema.
    """
    settings = get_settings()
    primary = (
        get_llm(use_fallback=use_fallback)
        .with_structured_output(schema)
        .with_retry(stop_after_attempt=max(1, max_retries))
    )

    if (
        not use_fallback
        and settings.gemini_fallback_model
        and settings.gemini_fallback_model != settings.gemini_model
    ):
        fallback = (
            get_llm(use_fallback=True)
            .with_structured_output(schema)
            .with_retry(stop_after_attempt=max(1, max_retries))
        )
        return primary.with_fallbacks([fallback])

    return primary
