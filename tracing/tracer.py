import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from config import LANGSMITH_API_KEY, LANGSMITH_PROJECT, TRACE_DB_PATH, TracingMode, TRACING_MODE


# ──────────────────────────────────────────────────────────────
# SQLite helpers
# ──────────────────────────────────────────────────────────────

def _ensure_db(db_path: str) -> None:
    """Create the SQLite database and tables if they don't exist yet."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS run_summaries (
            run_id              TEXT PRIMARY KEY,
            task                TEXT,
            started_at          TEXT,
            finished_at         TEXT,
            duration_sec        REAL,
            total_input_tokens  INTEGER,
            total_output_tokens INTEGER,
            total_cost_usd      REAL,
            llm_used            TEXT,
            fallback_triggered  INTEGER,
            cache_hit           INTEGER,
            cache_similarity    REAL,
            tavily_queries      TEXT,   -- JSON array
            tavily_result_counts TEXT,  -- JSON array
            critique_loops      INTEGER,
            rejection_reasons   TEXT,   -- JSON array
            final_verdict       TEXT,
            tracing_mode        TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS node_traces (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          TEXT,
            node_name       TEXT,
            started_at      TEXT,
            duration_sec    REAL,
            llm_used        TEXT,
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            cost_usd        REAL,
            extra           TEXT    -- JSON blob for node-specific fields
        )
    """)

    con.commit()
    con.close()


# ──────────────────────────────────────────────────────────────
# LangSmith setup (optional — graceful no-op if key missing)
# ──────────────────────────────────────────────────────────────

def _langsmith_available() -> bool:
    try:
        if not LANGSMITH_API_KEY:
            return False
        from langsmith import Client  # noqa: F401
        return True
    except ImportError:
        return False


# ──────────────────────────────────────────────────────────────
# Public Tracer class
# ──────────────────────────────────────────────────────────────

class Tracer:
    """
    Dual-destination tracer: writes to LangSmith (if configured) AND
    a local SQLite file simultaneously.

    Usage
    ─────
    tracer = Tracer(run_id="abc123", task="Analyse AAPL...")

    with tracer.node_span("tavily_search", llm_used="claude-sonnet-4-6") as span:
        # … do work …
        span["input_tokens"]  = 400
        span["output_tokens"] = 120
        span["cost_usd"]      = 0.002
        span["extra"]         = {"query": "AAPL supply chain", "results_count": 4}

    tracer.finish(state)   # call at the very end with the final AgentState
    """

    def __init__(self, run_id: str, task: str) -> None:
        self.run_id    = run_id
        self.task      = task
        self.started   = time.time()
        self._mode     = TRACING_MODE
        self._ls_ok    = _langsmith_available()
        self._node_records: list[dict] = []

        _ensure_db(TRACE_DB_PATH)

        if self._ls_ok:
            import os
            os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
            os.environ.setdefault("LANGCHAIN_PROJECT", LANGSMITH_PROJECT)
            os.environ.setdefault("LANGCHAIN_API_KEY", LANGSMITH_API_KEY)

    # ── Node span context manager ──────────────────────────

    @contextmanager
    def node_span(self, node_name: str, llm_used: str = "") -> Generator[dict, None, None]:
        """
        Context manager that times a node and collects its metrics.

        Yields a mutable dict — populate it inside the `with` block:
            span["input_tokens"]  = int
            span["output_tokens"] = int
            span["cost_usd"]      = float
            span["extra"]         = dict   # node-specific fields
        """
        span: dict[str, Any] = {
            "run_id":       self.run_id,
            "node_name":    node_name,
            "started_at":   datetime.now(timezone.utc).isoformat(),
            "llm_used":     llm_used,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd":     0.0,
            "extra":        {},
        }
        t0 = time.time()
        try:
            yield span
        finally:
            span["duration_sec"] = round(time.time() - t0, 3)
            self._node_records.append(span)

            # In dev mode: write each node immediately to SQLite
            if self._mode == TracingMode.DEV:
                self._write_node_to_sqlite(span)

    # ── Final summary writer ───────────────────────────────

    def finish(self, state: dict) -> None:
        """
        Called once at the end of a full agent run.
        Writes a summary row to SQLite and (if dev mode) any remaining node traces.
        """
        finished_at  = datetime.now(timezone.utc).isoformat()
        duration_sec = round(time.time() - self.started, 2)

        rejection_reasons = [
            r["extra"].get("rejection_reason", "")
            for r in self._node_records
            if r["node_name"] == "critique_results"
               and r["extra"].get("critique_verdict") == "REJECTED"
        ]

        summary = {
            "run_id":               self.run_id,
            "task":                 self.task,
            "started_at":           datetime.fromtimestamp(self.started, tz=timezone.utc).isoformat(),
            "finished_at":          finished_at,
            "duration_sec":         duration_sec,
            "total_input_tokens":   state.get("total_input_tokens", 0),
            "total_output_tokens":  state.get("total_output_tokens", 0),
            "total_cost_usd":       state.get("total_cost_usd", 0.0),
            "llm_used":             state.get("llm_used", ""),
            "fallback_triggered":   int(state.get("fallback_triggered", False)),
            "cache_hit":            int(state.get("cache_hit", False)),
            "cache_similarity":     state.get("cache_similarity_score", 0.0),
            "tavily_queries":       json.dumps(state.get("tavily_queries", [])),
            "tavily_result_counts": json.dumps(state.get("tavily_results_counts", [])),
            "critique_loops":       state.get("loop_count", 0),
            "rejection_reasons":    json.dumps(rejection_reasons),
            "final_verdict":        state.get("critique", ""),
            "tracing_mode":         self._mode.value,
        }

        self._write_summary_to_sqlite(summary)
        print(f"[Tracer] Run {self.run_id} finished — "
              f"cost={state.get('total_cost_usd', 0):.4f} USD | "
              f"loops={state.get('loop_count', 0)} | "
              f"duration={duration_sec}s")

    # ── SQLite writers ─────────────────────────────────────

    def _write_node_to_sqlite(self, span: dict) -> None:
        con = sqlite3.connect(TRACE_DB_PATH)
        con.execute("""
            INSERT INTO node_traces
              (run_id, node_name, started_at, duration_sec, llm_used,
               input_tokens, output_tokens, cost_usd, extra)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (
            span["run_id"],
            span["node_name"],
            span["started_at"],
            span.get("duration_sec", 0),
            span["llm_used"],
            span["input_tokens"],
            span["output_tokens"],
            span["cost_usd"],
            json.dumps(span["extra"]),
        ))
        con.commit()
        con.close()

    def _write_summary_to_sqlite(self, s: dict) -> None:
        con = sqlite3.connect(TRACE_DB_PATH)
        con.execute("""
            INSERT OR REPLACE INTO run_summaries
              (run_id, task, started_at, finished_at, duration_sec,
               total_input_tokens, total_output_tokens, total_cost_usd,
               llm_used, fallback_triggered, cache_hit, cache_similarity,
               tavily_queries, tavily_result_counts, critique_loops,
               rejection_reasons, final_verdict, tracing_mode)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            s["run_id"], s["task"], s["started_at"], s["finished_at"],
            s["duration_sec"], s["total_input_tokens"], s["total_output_tokens"],
            s["total_cost_usd"], s["llm_used"], s["fallback_triggered"],
            s["cache_hit"], s["cache_similarity"], s["tavily_queries"],
            s["tavily_result_counts"], s["critique_loops"],
            s["rejection_reasons"], s["final_verdict"], s["tracing_mode"],
        ))
        con.commit()
        con.close()


# ──────────────────────────────────────────────────────────────
# SQLite read helpers (used by FastAPI /traces endpoints)
# ──────────────────────────────────────────────────────────────

def fetch_run_summaries(limit: int = 50) -> list[dict]:
    """Returns the N most recent run summaries from SQLite."""
    _ensure_db(TRACE_DB_PATH)
    con = sqlite3.connect(TRACE_DB_PATH)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM run_summaries ORDER BY finished_at DESC LIMIT ?", (limit,)
    ).fetchall()
    con.close()
    results = []
    for r in rows:
        d = dict(r)
        d["tavily_queries"]       = json.loads(d["tavily_queries"] or "[]")
        d["tavily_result_counts"] = json.loads(d["tavily_result_counts"] or "[]")
        d["rejection_reasons"]    = json.loads(d["rejection_reasons"] or "[]")
        results.append(d)
    return results


def fetch_node_traces(run_id: str) -> list[dict]:
    """Returns all node-level traces for a given run_id."""
    _ensure_db(TRACE_DB_PATH)
    con = sqlite3.connect(TRACE_DB_PATH)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM node_traces WHERE run_id = ? ORDER BY id ASC", (run_id,)
    ).fetchall()
    con.close()
    results = []
    for r in rows:
        d = dict(r)
        d["extra"] = json.loads(d["extra"] or "{}")
        results.append(d)
    return results
