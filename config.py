import os
from enum import Enum
from pathlib import Path


def _load_local_env_file() -> None:
    """Load KEY=VALUE pairs from repository .env if present (without overriding real env vars)."""
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if value.startswith(('"', "'")) and value.endswith(('"', "'")) and len(value) >= 2:
            value = value[1:-1]

        os.environ.setdefault(key, value)


_load_local_env_file()

# ──────────────────────────────────────────────
# API Keys (set via environment variables)
# ──────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY    = os.getenv("TAVILY_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# LLM provider selection: "anthropic", "openai", "bedrock", or "azure_openai"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "bedrock").lower().strip()
ENABLE_FALLBACK = os.getenv("ENABLE_FALLBACK", "false").lower().strip() in {"1", "true", "yes", "on"}

# LangSmith project config
LANGSMITH_PROJECT  = os.getenv("LANGSMITH_PROJECT", "market-intelligence-agent")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# ──────────────────────────────────────────────
# LLM Model Names
# ──────────────────────────────────────────────
CLAUDE_MODEL    = "claude-sonnet-4-6"
OPENAI_MODEL    = "gpt-5"

# Embedding provider can be independent from LLM provider:
#   auto (default), openai, azure_openai
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").lower().strip()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
# Backward-compatible alias used by existing modules.
EMBEDDING_MODEL = OPENAI_EMBEDDING_MODEL

# AWS Bedrock settings
AWS_REGION = os.getenv("AWS_REGION", "us-east-2")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
BEDROCK_ANTHROPIC_VERSION = os.getenv("BEDROCK_ANTHROPIC_VERSION", "bedrock-2023-05-31")

# Azure OpenAI settings
AZURE_OPENAI_API_KEY        = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_ENDPOINT       = os.getenv("AZURE_OPENAI_ENDPOINT", "")          # e.g. https://YOUR_RESOURCE.openai.azure.com/
AZURE_OPENAI_API_VERSION    = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
AZURE_OPENAI_DEPLOYMENT     = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")         # chat model deployment name
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "")  # embedding deployment name

# ──────────────────────────────────────────────
# Token Cost Table (USD per 1M tokens)
# Update here if providers change pricing
# ──────────────────────────────────────────────
PRICING: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6": {
        "input":  3.00,
        "output": 15.00,
    },
    "gpt-4o-mini": {
        "input":  0.15,
        "output": 0.60,
    },
    "text-embedding-3-small": {
        "input":  0.02,
        "output": 0.00,
    },
    "anthropic.claude-3-5-sonnet-20240620-v1:0": {
        "input":  3.00,
        "output": 15.00,
    },
    "anthropic.claude-3-sonnet-20240229-v1:0": {
        "input":  3.00,
        "output": 15.00,
    },
    # Azure OpenAI — keyed by deployment name; update to match your deployment
    "azure_openai": {
        "input":  2.50,   # gpt-4o pricing; adjust if your deployment uses a different model
        "output": 10.00,
    },
}

# ──────────────────────────────────────────────
# Tracing Mode
# ──────────────────────────────────────────────
class TracingMode(str, Enum):
    DEV        = "dev"         # Full granular node-level traces
    PRODUCTION = "production"  # Summary-only traces

TRACING_MODE: TracingMode = TracingMode(os.getenv("TRACING_MODE", "dev"))

# ──────────────────────────────────────────────
# Vector DB / Cache Settings
# ──────────────────────────────────────────────
CHROMA_PERSIST_DIR  = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION   = "market_intelligence_cache"
CACHE_SIMILARITY_THRESHOLD = 0.82   # Cosine score above which a cache hit is considered valid
CACHE_MAX_AGE_HOURS        = 6      # Critique will flag data older than this as potentially stale

# ──────────────────────────────────────────────
# Agent Loop Settings
# ──────────────────────────────────────────────
MAX_CRITIQUE_LOOPS = 3   # Hard ceiling to prevent infinite re-fetch cycles
TAVILY_MAX_RESULTS = 4
TAVILY_SEARCH_DEPTH = "advanced"

# ──────────────────────────────────────────────
# SQLite Trace DB
# ──────────────────────────────────────────────
TRACE_DB_PATH = os.getenv("TRACE_DB_PATH", "./traces/traces.db")

# ──────────────────────────────────────────────
# FastAPI Settings
# ──────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Analyze stream timeout settings
# - ANALYZE_STREAM_IDLE_TIMEOUT_SEC: heartbeat interval while waiting for worker output
# - ANALYZE_TOTAL_TIMEOUT_SEC: hard cap for a single /analyze request
ANALYZE_STREAM_IDLE_TIMEOUT_SEC = int(os.getenv("ANALYZE_STREAM_IDLE_TIMEOUT_SEC", "15"))
ANALYZE_TOTAL_TIMEOUT_SEC = int(os.getenv("ANALYZE_TOTAL_TIMEOUT_SEC", "900"))
