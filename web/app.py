"""Minimal FastAPI Web Backend for the Talent Market Scout Agent (Phase 5E).

Wraps the exact same compiled LangGraph StateGraph (checkpointer + Store) used by
the CLI, exposing clean HTTP endpoints to start runs, handle `interrupt()` pauses,
resume via `Command(resume=...)`, and inspect/clear remembered user preferences.

Run locally from repo root:
    .venv\\Scripts\\uvicorn.exe web.app:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path
import sys
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.graph import build_graph, create_default_checkpointer  # noqa: E402
from talent_scout.memory import (  # noqa: E402
    PREFS_KEY,
    PREFS_NAMESPACE_PREFIX,
    PersistentMemoryStore,
    load_user_preferences,
)
from talent_scout.models import HiringRequest, MarketBrief, WorkMode  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartRunRequest(BaseModel):
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: str | None = None
    work_mode: WorkMode | None = None
    currency: str | None = None
    notes: str | None = None
    user_id: str = Field(default="default", min_length=1)
    enable_plan_approval: bool = False


class ResumeRunRequest(BaseModel):
    response: Any


def _format_graph_outcome(
    result: dict[str, Any],
    *,
    thread_id: str,
    user_id: str,
    store: Any,
) -> dict[str, Any]:
    """Convert raw LangGraph output into a clean API response (paused vs. completed)."""
    if "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
        return {
            "status": "paused",
            "thread_id": thread_id,
            "interrupt": payload if isinstance(payload, dict) else {"value": payload},
            "run_log": result.get("run_log") or [],
        }

    brief: MarketBrief | None = result.get("market_brief")
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief": brief.model_dump() if isinstance(brief, MarketBrief) else None,
        "markdown": result.get("markdown_brief") or "",
        "run_log": result.get("run_log") or [],
        "preferences": load_user_preferences(store, user_id),
    }


def create_app(
    *,
    checkpointer: Any | None = None,
    store: Any | None = None,
) -> FastAPI:
    """Create the FastAPI app with shared checkpointer and LangGraph Store."""
    application = FastAPI(
        title="Talent Market Scout Agent",
        description="Human-in-the-loop Talent Market Scout powered by LangGraph + LangChain.",
        version="0.1.0",
    )

    shared_checkpointer = (
        checkpointer if checkpointer is not None else create_default_checkpointer()
    )
    shared_store = (
        store
        if store is not None
        else PersistentMemoryStore(persistence_path=REPO_ROOT / ".talent_scout_memory.json")
    )

    graph_standard = build_graph(
        checkpointer=shared_checkpointer,
        store=shared_store,
        enable_plan_approval=False,
    )
    graph_plan_approval = build_graph(
        checkpointer=shared_checkpointer,
        store=shared_store,
        enable_plan_approval=True,
    )

    # Track per-thread metadata so /resume targets the matching compiled graph & user_id
    thread_registry: dict[str, dict[str, Any]] = {}

    @application.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        settings = get_settings()
        return {
            "status": "ok",
            "model": settings.gemini_model,
            "fallback_model": settings.gemini_fallback_model,
        }

    @application.get("/api/preferences/{user_id}")
    def get_preferences(user_id: str) -> dict[str, Any]:
        return {
            "user_id": user_id,
            "preferences": load_user_preferences(shared_store, user_id),
        }

    @application.delete("/api/preferences/{user_id}")
    def clear_preferences(user_id: str) -> dict[str, Any]:
        shared_store.put((PREFS_NAMESPACE_PREFIX, user_id), PREFS_KEY, {})
        return {"user_id": user_id, "preferences": {}}

    @application.post("/api/runs")
    def start_run(body: StartRunRequest) -> dict[str, Any]:
        thread_id = str(uuid.uuid4())
        user_id = body.user_id.strip() or "default"

        req = HiringRequest(
            role=body.role,
            location=body.location,
            seniority=body.seniority or None,
            work_mode=body.work_mode,
            currency=body.currency or None,
            raw_notes=body.notes or None,
        )

        active_graph = graph_plan_approval if body.enable_plan_approval else graph_standard
        thread_registry[thread_id] = {
            "user_id": user_id,
            "enable_plan_approval": body.enable_plan_approval,
        }
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

        try:
            result = active_graph.invoke({"request": req}, config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

        return _format_graph_outcome(
            result, thread_id=thread_id, user_id=user_id, store=shared_store
        )

    @application.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, body: ResumeRunRequest) -> dict[str, Any]:
        meta = thread_registry.get(thread_id)
        if not meta:
            raise HTTPException(status_code=404, detail=f"Unknown or expired thread_id '{thread_id}'.")

        active_graph = graph_plan_approval if meta["enable_plan_approval"] else graph_standard
        user_id = meta["user_id"]
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

        try:
            result = active_graph.invoke(Command(resume=body.response), config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent resume failed: {exc}") from exc

        return _format_graph_outcome(
            result, thread_id=thread_id, user_id=user_id, store=shared_store
        )

    return application


app = create_app()
