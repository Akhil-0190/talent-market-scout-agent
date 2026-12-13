"""Long-term user preference memory built on LangGraph's `InMemoryStore` (Tier 3 Stretch Goal).

Stores per-user preferences (such as preferred output `currency` and `work_mode`)
under namespace `("user_preferences", user_id)` so preferences carry across separate
graph runs and threads.

`PersistentMemoryStore` subclasses LangGraph's official `InMemoryStore` and optionally
syncs preference items to a lightweight local JSON file so CLI runs also persist memory
across separate terminal invocations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

PREFS_NAMESPACE_PREFIX = "user_preferences"
PREFS_KEY = "defaults"


class PersistentMemoryStore(InMemoryStore):
    """LangGraph InMemoryStore with optional JSON file persistence for CLI sessions."""

    def __init__(self, persistence_path: Path | None = None) -> None:
        super().__init__()
        self._persistence_path = persistence_path
        self._snapshot: dict[str, dict[str, Any]] = {}
        if persistence_path and persistence_path.exists():
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._persistence_path:
            return
        try:
            raw = json.loads(self._persistence_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._snapshot = raw
                for user_id, prefs in raw.items():
                    if isinstance(prefs, dict):
                        super().put((PREFS_NAMESPACE_PREFIX, user_id), PREFS_KEY, prefs)
        except Exception:
            # Never crash startup if a local cache file is malformed
            self._snapshot = {}

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any], *args, **kwargs) -> None:
        super().put(namespace, key, value, *args, **kwargs)
        if (
            self._persistence_path
            and len(namespace) == 2
            and namespace[0] == PREFS_NAMESPACE_PREFIX
            and key == PREFS_KEY
        ):
            self._snapshot[namespace[1]] = dict(value)
            try:
                self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
                self._persistence_path.write_text(
                    json.dumps(self._snapshot, indent=2), encoding="utf-8"
                )
            except Exception:
                pass


def load_user_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    """Read saved preference dict for `user_id` from a LangGraph Store."""
    if store is None or not user_id:
        return {}
    item = store.get((PREFS_NAMESPACE_PREFIX, user_id), PREFS_KEY)
    if item is None or not isinstance(item.value, dict):
        return {}
    return dict(item.value)


def save_user_preferences(
    store: BaseStore | None,
    user_id: str,
    *,
    currency: str | None = None,
    work_mode: str | None = None,
) -> dict[str, Any]:
    """Merge and persist non-null preferences for `user_id` into the LangGraph Store."""
    if store is None or not user_id:
        return {}
    existing = load_user_preferences(store, user_id)
    updated = dict(existing)
    if currency:
        updated["currency"] = currency.strip().upper()
    if work_mode:
        updated["work_mode"] = work_mode.strip().lower()

    if updated != existing:
        store.put((PREFS_NAMESPACE_PREFIX, user_id), PREFS_KEY, updated)
    return updated
