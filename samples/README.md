# Sample Runs

Both runs below were executed live against the **Adzuna Jobs API** and **Google Gemini** (`gemini-3.5-flash-lite`) via the Talent Market Scout Agent.

| # | Scenario | Initial Input | HITL Pause? | Output Files |
|---|---|---|---|---|
| **1** | **Clear request** *(goes straight through + demonstrates LangGraph `Store` currency memory)* | `role="Data Analyst"`, `location="Bangalore, India"` (currency omitted; `USD` loaded automatically from `Store`) | **No** (skipped `clarify`) | [`brief.md`](./01_clear_data_analyst_bangalore/brief.md) · [`brief.json`](./01_clear_data_analyst_bangalore/brief.json) |
| **2** | **Ambiguous request** *(triggers HITL clarification + optional 2nd Search Plan approval pause)* | `role="Engineer"`, `location="Texas"` | **Yes** — 2 clarifying questions + plan approval (`max_days_old` edited to `45`) | [`brief.md`](./02_ambiguous_engineer_texas/brief.md) · [`brief.json`](./02_ambiguous_engineer_texas/brief.json) |

### Clarifying Questions Asked in Run #2 (`Engineer, Texas`)
1. **Q:** *What specific type of engineering role are you hiring for (e.g., Software Engineer, Mechanical Engineer, Civil Engineer)?*  
   **A:** `Software Engineer`
2. **Q:** *Which specific city or metro area in Texas are you targeting, or is this a remote/statewide search?*  
   **A:** `Austin, Texas`
