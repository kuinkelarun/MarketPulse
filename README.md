# Market Intelligence Agent

A self-correcting market research agent built with LangGraph, supporting four interchangeable LLM providers (Anthropic, OpenAI, AWS Bedrock, Azure OpenAI), Tavily web search, and ChromaDB — with full traceability and a FastAPI web UI.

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

## Quickstart (Local Development in venv)

Use the same venv setup for all providers, then choose one provider path below.

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start from `.env.template`

Copy [.env.template](.env.template) to your local `.env` or export values into the shell you will run the app from.

### 4. Choose one provider setup

Embedding provider is configured independently from LLM provider:
- `EMBEDDING_PROVIDER=auto` (default) keeps prior behavior: Azure embeddings when `LLM_PROVIDER=azure_openai`, otherwise OpenAI embeddings.
- `EMBEDDING_PROVIDER=openai` always uses OpenAI embeddings.
- `EMBEDDING_PROVIDER=azure_openai` always uses Azure OpenAI embeddings.

Examples:
- Anthropic LLM + Azure embeddings: `LLM_PROVIDER=anthropic` and `EMBEDDING_PROVIDER=azure_openai`
- Anthropic LLM + OpenAI embeddings: `LLM_PROVIDER=anthropic` and `EMBEDDING_PROVIDER=openai`

#### Bedrock-only setup

Use this when you do not want an Anthropic API key.

Windows PowerShell:

```powershell
$env:LLM_PROVIDER="bedrock"
$env:EMBEDDING_PROVIDER="auto"
$env:ENABLE_FALLBACK="false"
$env:TAVILY_API_KEY="tvly-REPLACE_ME"
$env:AWS_REGION="us-east-2"
$env:BEDROCK_MODEL_ID="anthropic.claude-3-5-sonnet-20240620-v1:0"
$env:BEDROCK_ANTHROPIC_VERSION="bedrock-2023-05-31"
$env:AWS_ACCESS_KEY_ID="REPLACE_ME"
$env:AWS_SECRET_ACCESS_KEY="REPLACE_ME"
$env:AWS_SESSION_TOKEN="REPLACE_ME"
```

macOS/Linux:

```bash
export LLM_PROVIDER="bedrock"
export EMBEDDING_PROVIDER="auto"
export ENABLE_FALLBACK="false"
export TAVILY_API_KEY="tvly-REPLACE_ME"
export AWS_REGION="us-east-2"
export BEDROCK_MODEL_ID="anthropic.claude-3-5-sonnet-20240620-v1:0"
export BEDROCK_ANTHROPIC_VERSION="bedrock-2023-05-31"
export AWS_ACCESS_KEY_ID="REPLACE_ME"
export AWS_SECRET_ACCESS_KEY="REPLACE_ME"
export AWS_SESSION_TOKEN="REPLACE_ME"
```

#### OpenAI-only setup

Use this when you want the app to run on OpenAI chat + embeddings.

Windows PowerShell:

```powershell
$env:LLM_PROVIDER="openai"
$env:EMBEDDING_PROVIDER="openai"
$env:ENABLE_FALLBACK="false"
$env:OPENAI_API_KEY="sk-REPLACE_ME"
$env:TAVILY_API_KEY="tvly-REPLACE_ME"
```

macOS/Linux:

```bash
export LLM_PROVIDER="openai"
export EMBEDDING_PROVIDER="openai"
export ENABLE_FALLBACK="false"
export OPENAI_API_KEY="sk-REPLACE_ME"
export TAVILY_API_KEY="tvly-REPLACE_ME"
```

#### Anthropic setup

Use this if you want Anthropic Claude via direct API key.

Windows PowerShell:

```powershell
$env:LLM_PROVIDER="anthropic"
$env:EMBEDDING_PROVIDER="openai"
$env:ENABLE_FALLBACK="true"
$env:ANTHROPIC_API_KEY="sk-ant-REPLACE_ME"
$env:OPENAI_API_KEY="sk-REPLACE_ME"
$env:TAVILY_API_KEY="tvly-REPLACE_ME"
```

macOS/Linux:

```bash
export LLM_PROVIDER="anthropic"
export EMBEDDING_PROVIDER="openai"
export ENABLE_FALLBACK="true"
export ANTHROPIC_API_KEY="sk-ant-REPLACE_ME"
export OPENAI_API_KEY="sk-REPLACE_ME"
export TAVILY_API_KEY="tvly-REPLACE_ME"
```

#### Azure OpenAI setup

Use this when you have an Azure OpenAI resource with deployed chat and embedding models.
You need three deployment names from your Azure portal:
- A chat model deployment (e.g. `gpt-4o`)
- An embedding model deployment (e.g. `text-embedding-3-small`)
- The resource endpoint and API key from **Azure OpenAI Studio → Keys and Endpoint**

Windows PowerShell:

```powershell
$env:LLM_PROVIDER="azure_openai"
$env:EMBEDDING_PROVIDER="azure_openai"
$env:ENABLE_FALLBACK="false"
$env:TAVILY_API_KEY="tvly-REPLACE_ME"
$env:AZURE_OPENAI_API_KEY="REPLACE_ME"
$env:AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE.openai.azure.com/"
$env:AZURE_OPENAI_API_VERSION="2024-02-01"
$env:AZURE_OPENAI_DEPLOYMENT="REPLACE_WITH_CHAT_DEPLOYMENT_NAME"
$env:AZURE_OPENAI_EMBEDDING_DEPLOYMENT="REPLACE_WITH_EMBEDDING_DEPLOYMENT_NAME"
```

macOS/Linux:

```bash
export LLM_PROVIDER="azure_openai"
export EMBEDDING_PROVIDER="azure_openai"
export ENABLE_FALLBACK="false"
export TAVILY_API_KEY="tvly-REPLACE_ME"
export AZURE_OPENAI_API_KEY="REPLACE_ME"
export AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE.openai.azure.com/"
export AZURE_OPENAI_API_VERSION="2024-02-01"
export AZURE_OPENAI_DEPLOYMENT="REPLACE_WITH_CHAT_DEPLOYMENT_NAME"
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT="REPLACE_WITH_EMBEDDING_DEPLOYMENT_NAME"
```

Note: `AZURE_OPENAI_DEPLOYMENT` is the name you gave your deployment in Azure, not the underlying model name.

### 5. Run the app

```bash
python main.py
```

Open http://localhost:8000.

### 6. Smoke test

Health check:

```bash
curl http://localhost:8000/health
```

Run one analysis request:

```bash
curl -N -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"task":"Summarize key market-moving AI chip news in the last 72 hours"}'
```

PowerShell alternative for health:

```powershell
Invoke-RestMethod -Method GET -Uri "http://localhost:8000/health"
```

### 7. Troubleshooting

1. If the wrong Python is used, reactivate the venv.
2. If a provider call fails, confirm the matching API key or AWS credentials are present in the same shell session.
3. For Bedrock, confirm the model is enabled in your AWS region and the temporary credentials are still valid.
4. For Azure OpenAI, confirm the endpoint URL ends with `/` and the deployment names match exactly what is shown in Azure OpenAI Studio.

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

| Model / Provider                          | Input ($/1M) | Output ($/1M) | Provider |
|-------------------------------------------|-------------|---------------|----------|
| claude-sonnet-4-6                         | $3.00       | $15.00        | Anthropic |
| anthropic.claude-3-5-sonnet-20240620-v1:0 | $3.00       | $15.00        | Bedrock |
| anthropic.claude-3-sonnet-20240229-v1:0   | $3.00       | $15.00        | Bedrock |
| gpt-4o-mini                               | $0.15       | $0.60         | OpenAI |
| azure_openai (any deployment)             | $2.50       | $10.00        | Azure OpenAI |
| text-embedding-3-small                    | $0.02       | $0.00         | OpenAI embeddings |

For Azure OpenAI the `azure_openai` pricing key applies regardless of the underlying model.
Update `config.py → PRICING["azure_openai"]` to match your actual deployment's rate.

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
