"""
WatchlistManager
────────────────
Stub for Phase 2: Portfolio Monitoring.

Stores a list of ticker symbols / asset names. When scheduling is added,
the agent can be invoked automatically for each item in the watchlist.

Current capabilities:
  • Add / remove / list watchlist items
  • Persist to a local JSON file

Future capabilities (not yet implemented):
  • Scheduled runs (APScheduler / Celery)
  • Per-ticker result history
  • Alert thresholds (e.g. notify if critique flags a structural risk)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


WATCHLIST_PATH = Path("./watchlist/watchlist.json")


class WatchlistManager:
    def __init__(self) -> None:
        WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict = self._load()

    # ── CRUD ───────────────────────────────────────────────

    def add(self, ticker: str, description: str = "") -> dict:
        """Add a ticker/asset to the watchlist."""
        key = ticker.upper().strip()
        if key in self._data:
            return {"status": "already_exists", "ticker": key}
        self._data[key] = {
            "ticker":      key,
            "description": description,
            "added_at":    datetime.now(timezone.utc).isoformat(),
            "last_run_at": None,
        }
        self._save()
        return {"status": "added", "ticker": key}

    def remove(self, ticker: str) -> dict:
        """Remove a ticker from the watchlist."""
        key = ticker.upper().strip()
        if key not in self._data:
            return {"status": "not_found", "ticker": key}
        del self._data[key]
        self._save()
        return {"status": "removed", "ticker": key}

    def list(self) -> list[dict]:
        """Returns all watchlist items sorted alphabetically."""
        return sorted(self._data.values(), key=lambda x: x["ticker"])

    def mark_run(self, ticker: str) -> None:
        """Updates last_run_at timestamp for a ticker."""
        key = ticker.upper().strip()
        if key in self._data:
            self._data[key]["last_run_at"] = datetime.now(timezone.utc).isoformat()
            self._save()

    # ── Persistence ────────────────────────────────────────

    def _load(self) -> dict:
        if WATCHLIST_PATH.exists():
            return json.loads(WATCHLIST_PATH.read_text())
        return {}

    def _save(self) -> None:
        WATCHLIST_PATH.write_text(json.dumps(self._data, indent=2))

    # ── Future: scheduled runner stub ─────────────────────

    def run_all(self) -> list[str]:
        """
        STUB — Placeholder for scheduled watchlist runs.

        Future implementation:
            from agent.graph import run_agent
            for item in self.list():
                task = f"Analyse recent market news and risks for {item['ticker']}."
                run_agent(task)
                self.mark_run(item['ticker'])
        """
        raise NotImplementedError(
            "Scheduled watchlist runs are not yet implemented. "
            "This will be added in Phase 2 with APScheduler integration."
        )
