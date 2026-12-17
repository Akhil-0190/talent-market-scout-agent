# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief — covering live demand & recency, normalized compensation benchmarks, canonicalized skills, hiring outlook, and auditable run notes.

---

## Graph Architecture

```mermaid
flowchart TD
    S([START]) --> A["intake<br/>(hydrate Store prefs + judge clarity)"]
    A --> B{"route_after_intake<br/>Clear?"}
    B -- "no" --> C["clarify<br/>(interrupt() -> Command(resume=...))"]
    C --> D["finalize_intake<br/>(save Store prefs)"]
    B -- "yes" --> D
    D --> E["plan_search<br/>(draft structured SearchPlan)"]
    E -. "optional 2nd pause" .-> E2["approve_plan<br/>(interrupt() approve/edit plan)"]
    E2 -.-> F["fetch_postings<br/>(LLM + @tool search_adzuna_jobs + dedupe)"]
    E --> F
    F --> G{"route_after_fetch<br/>Enough postings (>=15)<br/>or retries == 2?"}
    G -- "too few & retries < 2" --> H["broaden_search<br/>(widen titles/location/dates)"]
    H --> F
    G -- "yes or retries exhausted" --> I["finalize_fetch<br/>(log broadening/thin caveats)"]
    I -- "fan_out_batches (LangGraph Send)" --> J["extract_batch_worker<br/>(parallel chunks of 40)"]
    I -- "0 postings" --> K["compute_metrics<br/>(deterministic Python math)"]
    J --> K
    K --> L["write_brief<br/>(Pydantic MarketBrief + Markdown)"]
    L --> Z([END])
```

### Key Architectural Principles
1. **Zero LLM arithmetic (100% traceability):** The LLM performs semantic work (clarity detection, search planning, tool calling, relevance & skill extraction, brief synthesis). Deterministic Python ([`src/talent_scout/analytics.py`](src/talent_scout/analytics.py)) computes every count, recency bucket, employer ranking, salary normalization (hourly/daily/monthly → annual + FX), exact Q25/median/Q75 (middle 50%), disclosure percentage, and 1-count-per-posting skill tally.
2. **Side-effect-free `interrupt()`:** Because LangGraph re-executes a paused node from line 1 upon `Command(resume=...)`, `intake` runs the clarity LLM call while `clarify` calls `interrupt()` on line 1 — guaranteeing `intake` never runs twice.
3. **True pay-disclosure separation:** Adzuna returns ML-estimated salaries with `salary_is_predicted="1"`. Our parser converts this to a strict boolean and excludes predicted estimates from employer pay-disclosure rates so briefs never overstate transparency.

---

## Typed State Schema (`ScoutState`)

Defined in [`src/talent_scout/state.py`](src/talent_scout/state.py):

| Field | Type | Purpose |
|---|---|---|
| `request` | `HiringRequest` | Initial typed hiring request (hydrated with `Store` preferences if omitted). |
| `is_request_clear` | `bool` | Controls conditional edge #1 (`clarify` vs. `finalize_intake`). |
| `ambiguity_reason` | `str` | Short explanation shown to the user if paused. |
| `clarifying_questions` | `list[str]` | 1–3 targeted questions produced by `intake`. |
| `clarification_qa` | `list[ClarificationQA]` | Exact Q&A collected via `interrupt()` / `Command(resume=...)`. |
| `refined_request` | `HiringRequest` | Normalized target request used by all downstream nodes. |
| `search_plan` | `SearchPlan` | Validated `country_code`, 1–3 `title_variants`, `location`, `max_days_old`, `target_postings`. |
| `search_retries` | `int` | Broadening retry counter (hard-capped at `2`). |
| `executed_queries` | `Annotated[list[str], operator.add]` | Query signatures already executed so retries never duplicate API calls. |
| `raw_postings_count` | `int` | Total postings fetched before deduplication. |
| `postings` | `list[JobPosting]` | Deduplicated, URL-sanitized postings (by ID + normalized `(title, company, location)`). |
| `api_errors` | `Annotated[list[str], operator.add]` | Non-fatal API/batch warnings surfaced in Run Notes. |
| `batch_extractions` | `Annotated[list[PostingExtraction], operator.add]` | Parallel `Send` reducer merging per-posting relevance and skills across chunks. |
| `computed_metrics` | `dict[str, Any]` | Ground-truth Python metrics embedded into `MarketBrief.metrics_snapshot`. |
| `market_brief` | `MarketBrief` | Final Pydantic structured brief (with audited `run_notes`). |
| `markdown_brief` | `str` | Client-ready Markdown rendering of `market_brief`. |
| `assumptions` | `Annotated[list[str], operator.add]` | Accumulated transparent assumptions & caveats. |
| `run_log` | `Annotated[list[str], operator.add]` | Chronological node execution trace. |

---

## Confidence Tag Thresholds

Defined in [`src/talent_scout/config.py`](src/talent_scout/config.py) and computed deterministically in [`src/talent_scout/analytics.py`](src/talent_scout/analytics.py):

| Dimension | `High` | `Medium` | `Low` | Rationale |
|---|---|---|---|---|
| **Demand & volume** | `>= 25` relevant postings | `8–24` relevant postings | `< 8` relevant postings | Below 8 listings, employer concentration and recency signals are noisy. |
| **Compensation** | `>= 15` employer-disclosed salaries **and** `>= 25%` disclosure rate | `5–14` employer-disclosed salaries | `< 5` employer-disclosed salaries | Quartiles (Q25/median/Q75) become unstable below 5 disclosed data points; predicted salaries are excluded. |
| **Skills** | `>= 20` skill-bearing postings **and** top skill `>= 5` mentions | `>= 8` skill-bearing postings **and** top skill `>= 2` mentions | Otherwise | Calibrated on *skill-bearing* postings (not total postings) so Adzuna's ~500-char snippet truncation cannot inflate confidence. |

---

## Features Implemented

- **Minimum Bar (Core):** Explicit `StateGraph` + typed `ScoutState`; `interrupt()` + `Command(resume=...)` backed by allowlisted `MemorySaver`; conditional edges for clarity routing and bounded 2-retry search broadening; Adzuna API wrapped as a LangChain `@tool` bound to Gemini; Pydantic structured outputs (JSON + Markdown); edge-case resilience (`>200` postings, niche/0-result roles, vague Q&A, hourly/monthly/missing/predicted salaries, HTTP 429/5xx/timeouts).
- **Good to Have:** Parallel batch extraction via LangGraph `Send` API; structured-output retries + automatic fallback model (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`); optional 2nd HITL pause to approve/edit the `SearchPlan`; minimal FastAPI + single-page Web UI with JSON/Markdown downloads; Docker/Render deployment config.
- **Stretch Goal:** Long-term preference memory via LangGraph `Store` (`PersistentMemoryStore` subclassing `InMemoryStore`) remembering user `currency` and `work_mode` across separate runs and threads.

---

## Setup & Usage

### 1. Prerequisites
- Python **3.11+** (tested on Python 3.12.3)
- A **Google Gemini API key** ([Google AI Studio](https://aistudio.google.com/apikey))
- Free **Adzuna Jobs API** credentials (`ADZUNA_APP_ID` & `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com/))

### 2. Install Dependencies
```bash
git clone https://github.com/Akhil-0190/talent-market-scout-agent.git
cd talent-market-scout-agent

python -m venv .venv
# Windows:
.venv\Scripts\pip.exe install -r requirements.txt
# macOS / Linux:
# .venv/bin/pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your keys (never commit `.env`):
```bash
cp .env.example .env
```
Verify live API connectivity (uses 1 Adzuna call + 1 Gemini call):
```bash
.venv\Scripts\python.exe scripts\check_apis.py
```

### 4. Run via CLI
```bash
# Clear request (skips pause) and save JSON + Markdown outputs
.venv\Scripts\python.exe main.py --role "Data Analyst" --location "Bangalore, India" --output-dir out_run

# Ambiguous request (triggers Step 2 HITL pause & resumes via Command(resume=...))
.venv\Scripts\python.exe main.py --role "Engineer" --location "Texas"

# Optional: enable 2nd HITL pause (approve/edit SearchPlan) + LangGraph Store currency memory
.venv\Scripts\python.exe main.py --role "Data Analyst" --location "Bangalore, India" --currency USD --user-id akhil --approve-plan
```

### 5. Run the Minimal Web UI
```bash
.venv\Scripts\uvicorn.exe web.app:app --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
*(Container option: `docker build -t talent-scout . && docker run -p 8080:8080 --env-file .env talent-scout`)*

### 6. Run Offline Test Suite (0 API calls)
```bash
.venv\Scripts\pytest.exe -v
```
Runs 28 automated tests covering Pydantic invariants, real Adzuna fixture parsing, deduplication, simulated 429/timeout/403 recovery, HITL pause/resume, vague answers, bounded 2-retry broadening, `>200` posting parallel `Send` batching, hourly/monthly/INR/FX salary math, 0-posting runs, fallback-model failover, LangGraph `Store` persistence, and FastAPI endpoints.

---

## Sample Runs & Architecture Write-Up

- **Sample Runs (JSON + Markdown + Q&A):** See [`samples/README.md`](samples/README.md)
  - Clear request: [`samples/01_clear_data_analyst_bangalore/`](samples/01_clear_data_analyst_bangalore/brief.md)
  - Ambiguous request: [`samples/02_ambiguous_engineer_texas/`](samples/02_ambiguous_engineer_texas/brief.md)
- **1-Page Engineering Write-Up:** [`docs/writeup.md`](docs/writeup.md)

---

## Known Limitations

- **Truncated job descriptions:** Adzuna's public search API returns ~500-character intro snippets rather than full job descriptions, which under-counts skills listed later in postings. We do not scrape publisher URLs to respect site terms; skill confidence tags are calibrated accordingly.
- **Low employer pay disclosure:** In many markets, employers omit salaries (or Adzuna fills in ML-predicted estimates). Predicted salaries are explicitly excluded from disclosure stats.
- **Static reference FX rates:** Cross-currency normalization uses a static USD reference table (documented in Run Notes) rather than live FX feeds.
- **In-memory checkpointer:** `MemorySaver` works cleanly for single-process CLI and local web demos, but active paused threads do not survive server restarts (production would swap in `PostgresSaver` / `SqliteSaver`).

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
