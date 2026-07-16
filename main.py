"""
FastAPI Application
───────────────────
Endpoints:
  POST /analyze          → Run the agent (SSE stream of status events)
  GET  /traces           → List recent run summaries
  GET  /traces/{run_id}  → Granular node traces for a specific run
  GET  /cache/stats      → ChromaDB collection stats
  DELETE /cache          → Clear the vector cache
  GET  /watchlist        → List watchlist items
  POST /watchlist        → Add a ticker
  DELETE /watchlist/{t}  → Remove a ticker
  GET  /health           → Health check
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph import run_agent
from config import ANALYZE_STREAM_IDLE_TIMEOUT_SEC, ANALYZE_TOTAL_TIMEOUT_SEC
from db.vector_store import VectorStore
from tracing.tracer import fetch_node_traces, fetch_run_summaries
from watchlist.manager import WatchlistManager

# ──────────────────────────────────────────────
app = FastAPI(title="Market Intelligence Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_vstore    = VectorStore()
_watchlist = WatchlistManager()


# ──────────────────────────────────────────────
# Request / Response Models
# ──────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    task: str


class WatchlistAddRequest(BaseModel):
    ticker: str
    description: str = ""


# ──────────────────────────────────────────────
# SSE helper
# ──────────────────────────────────────────────

def sse_event(event: str, data: dict) -> str:
    """Formats a Server-Sent Event string."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    """
    Runs the agent pipeline and streams node-by-node status events via SSE.
    The frontend listens to these events to show live progress.
    """
    if not req.task.strip():
        raise HTTPException(status_code=400, detail="Task cannot be empty.")

    async def event_stream() -> AsyncGenerator[str, None]:
        yield sse_event("status", {"node": "start", "message": "Agent starting...", "task": req.task})
        await asyncio.sleep(0)

        try:
            # Run the agent in a thread (it's synchronous / blocking)
            loop = asyncio.get_event_loop()

            # Patch node functions to emit SSE events during execution
            # We use a queue to bridge sync agent → async SSE stream
            queue: asyncio.Queue = asyncio.Queue()
            stream_started = time.monotonic()

            def _run():
                import sys, io
                result = None
                # Capture print output and route to queue
                class SSECapture(io.StringIO):
                    def write(self, msg):
                        if msg.strip():
                            asyncio.run_coroutine_threadsafe(
                                queue.put({"type": "log", "message": msg.strip()}),
                                loop,
                            )
                        return len(msg)

                old_stdout = sys.stdout
                sys.stdout = SSECapture()
                try:
                    result = run_agent(req.task)
                except Exception as e:
                    asyncio.run_coroutine_threadsafe(queue.put({"type": "error", "message": str(e)}), loop)
                finally:
                    sys.stdout = old_stdout
                    if result is not None:
                        asyncio.run_coroutine_threadsafe(queue.put({"type": "done", "result": result}), loop)

            import concurrent.futures
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            executor.submit(_run)

            # Stream log messages from the queue until done
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=ANALYZE_STREAM_IDLE_TIMEOUT_SEC)
                except asyncio.TimeoutError:
                    elapsed = int(time.monotonic() - stream_started)
                    if elapsed >= ANALYZE_TOTAL_TIMEOUT_SEC:
                        yield sse_event("error", {
                            "message": (
                                f"Agent timed out after {ANALYZE_TOTAL_TIMEOUT_SEC}s. "
                                "Try a narrower query or increase ANALYZE_TOTAL_TIMEOUT_SEC."
                            )
                        })
                        break

                    yield sse_event("status", {
                        "node": "heartbeat",
                        "message": f"Still running... {elapsed}s elapsed",
                    })
                    await asyncio.sleep(0)
                    continue

                if item["type"] == "log":
                    yield sse_event("log", {"message": item["message"]})
                    await asyncio.sleep(0)

                elif item["type"] == "error":
                    yield sse_event("error", {"message": item["message"]})
                    break

                elif item["type"] == "done":
                    result = item["result"]
                    yield sse_event("complete", {
                        "run_id":            result.get("run_id", ""),
                        "final_output":      result.get("final_output", ""),
                        "llm_used":          result.get("llm_used", ""),
                        "fallback_triggered": result.get("fallback_triggered", False),
                        "cache_hit":         result.get("cache_hit", False),
                        "loop_count":        result.get("loop_count", 0),
                        "total_cost_usd":    result.get("total_cost_usd", 0.0),
                        "total_input_tokens": result.get("total_input_tokens", 0),
                        "total_output_tokens": result.get("total_output_tokens", 0),
                        "tavily_queries":    result.get("tavily_queries", []),
                    })
                    break

        except Exception as e:
            yield sse_event("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ──────────────────────────────────────────────
# Traces
# ──────────────────────────────────────────────

@app.get("/traces")
def get_traces(limit: int = 50):
    return fetch_run_summaries(limit=limit)


@app.get("/traces/{run_id}")
def get_trace_detail(run_id: str):
    nodes = fetch_node_traces(run_id)
    if not nodes:
        raise HTTPException(status_code=404, detail="No node traces found for this run_id.")
    return nodes


# ──────────────────────────────────────────────
# Cache
# ──────────────────────────────────────────────

@app.get("/cache/stats")
def cache_stats():
    return _vstore.collection_stats()


@app.delete("/cache")
def clear_cache():
    deleted = _vstore.clear()
    return {"status": "cleared", "deleted_count": deleted}


# ──────────────────────────────────────────────
# Watchlist
# ──────────────────────────────────────────────

@app.get("/watchlist")
def get_watchlist():
    return _watchlist.list()


@app.post("/watchlist")
def add_to_watchlist(req: WatchlistAddRequest):
    return _watchlist.add(ticker=req.ticker, description=req.description)


@app.delete("/watchlist/{ticker}")
def remove_from_watchlist(ticker: str):
    return _watchlist.remove(ticker=ticker)


# ──────────────────────────────────────────────
# Frontend — serve index.html at root
# ──────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
