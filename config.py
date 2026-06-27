import os
from enum import Enum

# ──────────────────────────────────────────────
# API Keys (set via environment variables)
# ──────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY    = os.getenv("TAVILY_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# LangSmith project config
LANGSMITH_PROJECT  = os.getenv("LANGSMITH_PROJECT", "market-intelligence-agent")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# ──────────────────────────────────────────────
# LLM Model Names
# ──────────────────────────────────────────────
CLAUDE_MODEL    = "claude-sonnet-4-6"
OPENAI_MODEL    = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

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
