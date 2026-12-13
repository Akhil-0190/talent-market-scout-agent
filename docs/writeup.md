# Talent Market Scout Agent — Architecture & Reflection Write-Up

## 1. Architecture

The agent is implemented as an explicit LangGraph `StateGraph` over a typed `ScoutState` (`TypedDict`) with strict Pydantic schemas (`models.py`) for every LLM input/output boundary.

**Graph Topology:**
`intake` → *(conditional: clear vs. ambiguous)* → `clarify` (optional) → `finalize_intake` → `plan_search` → `approve_plan` (optional 2nd pause) → `fetch_postings` → *(conditional: `<15` unique postings & `retries < 2`)* → `broaden_search` (loops back to `fetch_postings`, hard-capped at 2 retries) → `finalize_fetch` → *(LangGraph `Send` parallel fan-out in chunks of 40)* → `extract_batch_worker` → `compute_metrics` → `write_brief`.

**Key Structural Decisions:**
- **Separate LLM semantics from deterministic math:** LLMs excel at judging request ambiguity, planning searches, invoking tools (`@tool search_adzuna_jobs`), extracting canonical skills, and writing executive summaries — but they hallucinate arithmetic. `analytics.py` therefore computes every count, recency bucket, employer ranking, salary normalization (hourly/daily/monthly → annual + FX), exact Q25/median/Q75 (middle 50%), pay-disclosure percentage, and 1-count-per-posting skill tally in deterministic Python. After `write_brief` generates a Pydantic `MarketBrief`, a hard Python audit guardrail stamps verified state values onto `run_notes` and `metrics_snapshot`, guaranteeing 100% traceability back to real postings.
- **Reducer-ready state for parallel `Send`:** `batch_extractions`, `api_errors`, `assumptions`, and `run_log` use `Annotated[list[...], operator.add]` reducers, enabling `fan_out_batches` to process `>200` postings across concurrent `Send` workers without context-window overflow.
- **Centralized resilience & cross-run memory:** `config.py` wraps every structured LLM call with `.with_retry(stop_after_attempt=2)` and `.with_fallbacks(...)` (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`). A LangGraph `Store` (`PersistentMemoryStore` subclassing `InMemoryStore`) persists per-user `currency` and `work_mode` preferences across separate runs and threads.

---

## 2. Human-in-the-Loop

The graph uses LangGraph's native `interrupt()` and `Command(resume=...)` backed by a `MemorySaver` checkpointer (with explicit `JsonPlusSerializer(allowed_msgpack_modules=...)` model allowlisting).

- **Critical LangGraph invariant:** Resuming a paused node re-executes it from line 1. To ensure we never execute duplicate LLM calls on resume, `intake` runs the clarity judgment and writes `clarifying_questions` to state, while `clarify` calls `interrupt({"type": "clarification", ...})` as its **very first line** with zero pre-pause side effects.
- **Graceful handling of vague answers:** When the user answers ambiguously (e.g., *"not sure, whatever is standard"*) or leaves answers blank, `clarify` never loops infinitely; it selects a sensible market default and records it transparently in `assumptions` → `run_notes`.
- **Optional 2nd pause (`approve_plan`):** When enabled (`--approve-plan` in CLI or checkbox in the Web UI), a second `interrupt()` between `plan_search` and `fetch_postings` lets the user inspect and edit `title_variants`, `location`, or `max_days_old` before spending external API calls. Both CLI and FastAPI Web UI share the exact same `thread_id` checkpoint loop.

---

## 3. Failure Modes (Honest Self-Assessment)

Live testing surfaced several concrete limitations that we observed and documented honestly:
1. **Truncated job descriptions (~500 chars):** Adzuna's public search API returns only opening description previews. Because requirements/skills often appear below the fold, skill recall is systematically lower than on full JDs (e.g., 14–15 skill-bearing postings out of ~50). We calibrated `skills` confidence thresholds on *skill-bearing postings* rather than total postings so thin previews never receive misleading `High` confidence.
2. **Low employer salary disclosure & predicted-salary noise:** In US searches (e.g., Austin Software Engineer), 45 of 50 postings contained Adzuna ML-estimated salaries (`salary_is_predicted="1"`) rather than employer-published pay. While we exclude predicted values from disclosure stats to prevent false 100% transparency claims, this leaves small disclosed sample sizes (`n = 5–8`, `Medium` confidence).
3. **Adzuna multi-location query quirks:** Passing a comma-separated multi-city string like `"bangalore, chennai"` into Adzuna's `where` parameter skewed results almost entirely to Chennai rather than evenly sampling both metros. Multi-city searches really require separate per-city tool calls.
4. **Heuristic period normalization & static FX:** Period detection (hourly/daily/monthly vs. annual) uses currency-calibrated magnitude thresholds (with dedicated INR bounds so ₹8 LPA isn't misclassified as monthly), which could misclassify extreme outlier part-time roles; cross-currency conversion uses static reference FX rates rather than live quotes.
5. **Volatile thread persistence:** `MemorySaver` stores paused checkpoints in process RAM, meaning an interrupted web run is lost if the server restarts.

---

## 4. What's Next

With additional time and production infrastructure, I would prioritize:
1. **Durable persistence:** Swap `MemorySaver` / JSON-backed `Store` for `PostgresSaver` and `PostgresStore` so paused HITL threads and user preferences survive restarts and horizontal scaling.
2. **Multi-source job ingestion & full descriptions:** Combine Adzuna with direct ATS feeds (Greenhouse, Lever, Ashby) or publisher partner APIs to access full job descriptions for dramatically stronger skill extraction and cross-source deduplication.
3. **Multi-city query fan-out & live FX:** Split multi-location searches into parallel per-metro tool calls and fetch daily FX rates via a lightweight cached endpoint.
4. **Automated evaluation & streaming UX:** Add a LangSmith/golden-dataset eval suite measuring relevance precision, skill canonicalization F1, and brief faithfulness, plus Server-Sent Events (SSE) in the Web UI to stream live node progress instead of waiting for full run completion.
