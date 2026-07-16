from typing import Any, TypedDict


class AgentState(TypedDict):
    # ── Core task ──────────────────────────────────────────
    task: str                        # Original user query
    run_id: str                      # Unique ID for this agent run

    # ── Search & retrieval ────────────────────────────────
    search_query: str                # Current Tavily query (refined per loop)
    retrieved_docs: list[str]        # Raw text chunks accumulated across loops
    source_metadata: list[dict]      # Per-doc metadata: source, timestamp, score

    # ── Cache ─────────────────────────────────────────────
    cache_hit: bool                  # True if ChromaDB returned a valid fresh result
    cache_similarity_score: float    # Best cosine score from ChromaDB lookup

    # ── Critique ──────────────────────────────────────────
    critique: str                    # "APPROVED" | "REJECTED"
    critique_feedback: str           # Rejection reason (empty if approved)
    loop_count: int                  # How many Tavily→Critique cycles have run

    # ── LLM routing ───────────────────────────────────────
    llm_used: str                    # Which model produced the final synthesis
    fallback_triggered: bool         # True if OpenAI was used instead of Claude

    # ── Traceability ──────────────────────────────────────
    tavily_queries: list[str]        # Every query sent to Tavily across all loops
    tavily_results_counts: list[int] # Result count per Tavily call
    node_traces: list[dict]          # Granular per-node execution records
    total_input_tokens: int          # Accumulated across all LLM calls
    total_output_tokens: int
    total_cost_usd: float

    # ── Output ────────────────────────────────────────────
    final_output: str                # Synthesised market intelligence report

    # ── Search provider ───────────────────────────────────
    search_provider: str             # "tavily" | "duckduckgo"

    # ── Internal ──────────────────────────────────────────
    _bypass_cache: bool              # If True, skip vector DB lookup (compare runs)
    _tracer: Any                     # Tracer instance injected by graph.py
