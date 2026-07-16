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


# ──────────────────────────────────────────────
# Shared agent runner (bridges sync agent → async queue)
# ──────────────────────────────────────────────

def _submit_agent_run(
    task: str,
    queue: asyncio.Queue,
    loop: asyncio.AbstractEventLoop,
    search_provider: str = "tavily",
    bypass_cache: bool = False,
    provider_label: str = "",
) -> None:
    """Runs run_agent() in the current thread, routing output to an async queue."""
    import io
    import sys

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
    result = None
    try:
        result = run_agent(task, search_provider=search_provider, bypass_cache=bypass_cache)
    except Exception as e:
        asyncio.run_coroutine_threadsafe(
            queue.put({"type": "error", "message": str(e)}),
            loop,
        )
    finally:
        sys.stdout = old_stdout
        if result is not None:
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "done", "result": result, "provider": search_provider}),
                loop,
            )


async def _drain_queue(
    queue: asyncio.Queue,
    stream_started: float,
    extra_event_fields: dict | None = None,
) -> AsyncGenerator[str, None]:
    """Drains an agent queue and yields SSE events. extra_event_fields added to complete/error."""
    extra = extra_event_fields or {}
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=ANALYZE_STREAM_IDLE_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            elapsed = int(time.monotonic() - stream_started)
            if elapsed >= ANALYZE_TOTAL_TIMEOUT_SEC:
                yield sse_event("error", {"message": f"Agent timed out after {ANALYZE_TOTAL_TIMEOUT_SEC}s.", **extra})
                break
            yield sse_event("status", {"node": "heartbeat", "message": f"Still running... {elapsed}s elapsed"})
            await asyncio.sleep(0)
            continue

        if item["type"] == "log":
            yield sse_event("log", {"message": item["message"], **extra})
            await asyncio.sleep(0)
        elif item["type"] == "error":
            yield sse_event("error", {"message": item["message"], **extra})
            break
        elif item["type"] == "done":
            result = item["result"]
            yield sse_event("complete", {
                "run_id":             result.get("run_id", ""),
                "final_output":       result.get("final_output", ""),
                "llm_used":           result.get("llm_used", ""),
                "fallback_triggered": result.get("fallback_triggered", False),
                "cache_hit":          result.get("cache_hit", False),
                "loop_count":         result.get("loop_count", 0),
                "total_cost_usd":     result.get("total_cost_usd", 0.0),
                "total_input_tokens": result.get("total_input_tokens", 0),
                "total_output_tokens": result.get("total_output_tokens", 0),
                "tavily_queries":     result.get("tavily_queries", []),
                **extra,
            })
            break


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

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
            import concurrent.futures
            loop  = asyncio.get_event_loop()
            queue: asyncio.Queue = asyncio.Queue()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            executor.submit(_submit_agent_run, req.task, queue, loop)
            async for chunk in _drain_queue(queue, time.monotonic()):
                yield chunk
        except Exception as e:
            yield sse_event("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/compare")
async def compare(req: AnalyzeRequest):
    """
    Runs Tavily and DuckDuckGo pipelines concurrently for the same task.
    Streams SSE events with a 'provider' field so the frontend can route
    each event to the correct panel. Cache is bypassed for both runs.
    """
    if not req.task.strip():
        raise HTTPException(status_code=400, detail="Task cannot be empty.")

    async def event_stream() -> AsyncGenerator[str, None]:
        yield sse_event("status", {"node": "start", "message": "Starting comparison...", "task": req.task})
        await asyncio.sleep(0)
        try:
            import concurrent.futures
            loop = asyncio.get_event_loop()
            tavily_q: asyncio.Queue = asyncio.Queue()
            ddg_q:    asyncio.Queue = asyncio.Queue()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            executor.submit(_submit_agent_run, req.task, tavily_q, loop, "tavily",     True, "Tavily")
            executor.submit(_submit_agent_run, req.task, ddg_q,    loop, "duckduckgo", True, "DDG")

            tavily_done = False
            ddg_done    = False
            stream_started = time.monotonic()

            while not (tavily_done and ddg_done):
                # Poll both queues each iteration
                for q, provider, is_done_flag in [
                    (tavily_q, "tavily",     tavily_done),
                    (ddg_q,    "duckduckgo", ddg_done),
                ]:
                    if is_done_flag:
                        continue
                    try:
                        item = q.get_nowait()
                    except asyncio.QueueEmpty:
                        continue

                    if item["type"] == "log":
                        yield sse_event("log", {"message": item["message"], "provider": provider})
                    elif item["type"] == "error":
                        yield sse_event("error", {"message": item["message"], "provider": provider})
                        if provider == "tavily":
                            tavily_done = True
                        else:
                            ddg_done = True
                    elif item["type"] == "done":
                        result = item["result"]
                        yield sse_event("complete", {
                            "provider":           provider,
                            "run_id":             result.get("run_id", ""),
                            "final_output":       result.get("final_output", ""),
                            "llm_used":           result.get("llm_used", ""),
                            "fallback_triggered": result.get("fallback_triggered", False),
                            "cache_hit":          result.get("cache_hit", False),
                            "loop_count":         result.get("loop_count", 0),
                            "total_cost_usd":     result.get("total_cost_usd", 0.0),
                            "total_input_tokens": result.get("total_input_tokens", 0),
                            "total_output_tokens": result.get("total_output_tokens", 0),
                        })
                        if provider == "tavily":
                            tavily_done = True
                        else:
                            ddg_done = True

                elapsed = int(time.monotonic() - stream_started)
                if elapsed >= ANALYZE_TOTAL_TIMEOUT_SEC:
                    yield sse_event("error", {"message": f"Compare timed out after {ANALYZE_TOTAL_TIMEOUT_SEC}s."})
                    break

                await asyncio.sleep(0.1)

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
