# Market Intelligence Agent

A self-correcting market research agent built with LangGraph, Claude (primary), OpenAI (fallback), Tavily, and ChromaDB — with full traceability and a FastAPI web UI.

---

## Architecture

```
[Web UI]
   │
   ▼
[FastAPI + SSE]
   │
   ▼
[LangGraph Graph]
   │
   ├──> [1] check_cache      → ChromaDB similarity search
   │         │
   │    (always proceeds to Tavily to let critique assess freshness)
   │         ▼
   ├──> [2] tavily_search    → Live web search (Tavily advanced news)
   │         │
   │         ▼
   ├──> [3] critique_results → LLM evaluates sufficiency + freshness
   │         │
   │    REJECTED ──────────────────────> [2] tavily_search (max 3 loops)
   │         │
   │    APPROVED
   │         ▼
   └──> [4] synthesis        → Final report (Claude → OpenAI fallback)
                                    │
                               ChromaDB cache write
                               SQLite + LangSmith trace write
```

---

## Setup

### 1. Clone and install

```bash
cd market_agent
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export TAVILY_API_KEY="tvly-..."
export LANGSMITH_API_KEY="ls__..."       # optional but recommended
export LANGSMITH_PROJECT="market-agent"  # optional
export TRACING_MODE="dev"               # "dev" or "production"
```

### 3. Run

```bash
python main.py
```

Open `http://localhost:8000` in your browser.

---

## Tracing Modes

| Mode         | SQLite node traces | SQLite run summary | LangSmith |
|--------------|--------------------|--------------------|-----------|
| `dev`        | ✅ per node        | ✅                 | ✅        |
| `production` | ❌                 | ✅                 | ✅        |

Set `TRACING_MODE` environment variable to switch.

---

## API Endpoints

| Method   | Path                  | Description                          |
|----------|-----------------------|--------------------------------------|
| POST     | `/analyze`            | Run agent (SSE stream)               |
| GET      | `/traces`             | List recent run summaries            |
| GET      | `/traces/{run_id}`    | Node-level traces for a run          |
| GET      | `/cache/stats`        | ChromaDB collection stats            |
| DELETE   | `/cache`              | Clear the vector cache               |
| GET      | `/watchlist`          | List watchlist tickers               |
| POST     | `/watchlist`          | Add a ticker `{"ticker": "AAPL"}`    |
| DELETE   | `/watchlist/{ticker}` | Remove a ticker                      |

---

## Cost Estimation

Pricing is configured in `config.py` under `PRICING`. Update values there if providers change rates — no other files need touching.

| Model                    | Input ($/1M) | Output ($/1M) |
|--------------------------|-------------|---------------|
| claude-sonnet-4-6        | $3.00       | $15.00        |
| gpt-4o-mini              | $0.15       | $0.60         |
| text-embedding-3-small   | $0.02       | $0.00         |

---

## File Structure

```
market_agent/
├── main.py                  FastAPI application
├── config.py                All settings, keys, pricing, thresholds
├── requirements.txt
├── README.md
├── agent/
│   ├── graph.py             LangGraph topology + routing logic
│   ├── nodes.py             Node functions (cache, search, critique, synthesis)
│   ├── state.py             AgentState TypedDict
│   └── llm_router.py        Claude-primary / OpenAI-fallback caller
├── db/
│   └── vector_store.py      ChromaDB wrapper with smart cache expiry
├── tracing/
│   ├── tracer.py            Dual-write: LangSmith + SQLite
│   └── cost_calculator.py   Token → USD conversion
├── watchlist/
│   └── manager.py           Watchlist CRUD (Phase 2 stub)
├── frontend/
│   └── index.html           Single-page UI (Query, Traces, Cache tabs)
├── chroma_db/               Auto-created: ChromaDB persistence
└── traces/
    └── traces.db            Auto-created: SQLite trace database
```

---

## Extending for Portfolio Monitoring (Phase 2)

The `WatchlistManager` in `watchlist/manager.py` is already wired up. To add scheduled runs:

1. `pip install apscheduler`
2. Implement `WatchlistManager.run_all()` — the stub is ready
3. Add a scheduler to `main.py` on startup

```python
from apscheduler.schedulers.background import BackgroundScheduler
scheduler = BackgroundScheduler()
scheduler.add_job(watchlist.run_all, 'interval', hours=6)
scheduler.start()
```
