"""
Agent Nodes
───────────
Each function is a LangGraph node. Every node:
  1. Opens a tracer span to record its execution metrics
  2. Does its work
  3. Populates the span with token counts, cost, and node-specific extras
  4. Returns a partial AgentState dict (LangGraph merges it into global state)
"""

from __future__ import annotations

import json

from agent.llm_router import LLMRouter
from agent.search_providers import search_duckduckgo, search_tavily
from agent.state import AgentState
from config import (
    CACHE_MAX_AGE_HOURS,
    MAX_CRITIQUE_LOOPS,
    TAVILY_MAX_RESULTS,
)
from db.vector_store import VectorStore
from tracing.cost_calculator import CostCalculator
from tracing.tracer import Tracer

# ── Shared singletons ──────────────────────────────────────────
_llm    = LLMRouter()
_vstore = VectorStore()


# ──────────────────────────────────────────────────────────────
# Node 1 — Cache Check
# ──────────────────────────────────────────────────────────────

def check_vector_db_node(state: AgentState) -> dict:
    """
    Queries ChromaDB for semantically similar past research.
    Populates cache_hit, cache_similarity_score, and retrieved_docs.
    """
    tracer: Tracer = state["_tracer"]  # injected by graph.py before first node
    print("─── [1/4] CHECKING VECTOR DATABASE CACHE ───")

    with tracer.node_span("check_cache") as span:
        if state.get("_bypass_cache"):
            print("     Cache bypassed (compare mode)")
            result_hit, result_score, result_age = False, 0.0, 0.0
            result_docs, result_meta = [], []
        else:
            result = _vstore.lookup(state["task"])
            result_hit   = result.hit
            result_score = result.score
            result_age   = result.age_hours
            result_docs  = result.docs if result.hit else []
            result_meta  = result.metadata if result.hit else []
            print(f"     Cache hit={result_hit} | score={result_score} | age={result_age}h")

        span["extra"] = {
            "cache_hit":        result_hit,
            "similarity_score": result_score,
            "age_hours":        result_age,
            "docs_returned":    len(result_docs),
        }

    return {
        "cache_hit":             result_hit,
        "cache_similarity_score": result_score,
        "retrieved_docs":        result_docs,
        "source_metadata":       result_meta,
        "loop_count":            0,
        "tavily_queries":        [],
        "tavily_results_counts": [],
    }


# ──────────────────────────────────────────────────────────────
# Node 2 — Web Search (Tavily or DuckDuckGo)
# ──────────────────────────────────────────────────────────────

def web_search_node(state: AgentState) -> dict:
    """
    Fires a web search using the provider specified in state["search_provider"].
    Uses either the original task (first loop) or the refined query from critique.
    Appends new documents to retrieved_docs.
    """
    tracer: Tracer = state["_tracer"]
    loop     = state.get("loop_count", 0)
    provider = state.get("search_provider", "tavily")
    label    = "TAVILY" if provider == "tavily" else "DUCKDUCKGO"
    print(f"─── [2/4] {label} WEB SEARCH (loop {loop + 1}/{MAX_CRITIQUE_LOOPS}) ───")

    with tracer.node_span("web_search") as span:
        query = state.get("search_query") or state["task"]

        if provider == "duckduckgo":
            results = search_duckduckgo(query, max_results=TAVILY_MAX_RESULTS)
        else:
            results = search_tavily(query, max_results=TAVILY_MAX_RESULTS)

        new_docs = [r["content"] for r in results]
        new_meta = [{"source": provider, "url": r["url"], "title": r["title"]} for r in results]

        print(f"     Query: '{query}' → {len(new_docs)} results")

        span["extra"] = {
            "query":          query,
            "results_count":  len(new_docs),
            "loop_count":     loop + 1,
            "provider":       provider,
        }

    combined_docs  = list(state.get("retrieved_docs", [])) + new_docs
    combined_meta  = list(state.get("source_metadata", [])) + new_meta
    prev_queries   = list(state.get("tavily_queries", []))
    prev_counts    = list(state.get("tavily_results_counts", []))

    return {
        "retrieved_docs":        combined_docs,
        "source_metadata":       combined_meta,
        "loop_count":            loop + 1,
        "tavily_queries":        prev_queries + [query],
        "tavily_results_counts": prev_counts  + [len(new_docs)],
    }


# ──────────────────────────────────────────────────────────────
# Node 3 — Critique
# ──────────────────────────────────────────────────────────────

def critique_node(state: AgentState) -> dict:
    """
    Uses the LLM to evaluate whether the retrieved docs are:
      • Sufficient to answer the task
      • Fresh enough (flags if age > CACHE_MAX_AGE_HOURS)
      • Complete enough (covers recency, risks, catalysts)

    Returns APPROVED or REJECTED with a refined search query.
    """
    tracer: Tracer = state["_tracer"]
    loop     = state.get("loop_count", 0)
    print("─── [3/4] CRITIQUING RESEARCH RESULTS ───")

    # Hard ceiling: approve regardless after MAX loops
    if loop >= MAX_CRITIQUE_LOOPS:
        print(f"     Max loops ({MAX_CRITIQUE_LOOPS}) reached — forcing APPROVED")
        return {"critique": "APPROVED", "critique_feedback": "Max loops reached.", "search_query": ""}

    with tracer.node_span("critique_results") as span:
        context_text = " ".join(state.get("retrieved_docs", []))[:8000]  # truncate for prompt

        # Include age info so the model can judge freshness
        age_info = ""
        metadata = state.get("source_metadata", [])
        if metadata and state.get("cache_hit"):
            age_hours = state.get("cache_similarity_score", 0)
            age_info  = f"Note: Cached data is approximately {state.get('cache_similarity_score', '?')} hours old."

        critique_prompt = f"""
You are a senior financial research editor. Evaluate whether the gathered context is sufficient to produce a high-quality market intelligence report.

USER OBJECTIVE: {state["task"]}

GATHERED CONTEXT (truncated to 8000 chars):
{context_text}

{age_info}

Evaluate strictly against these criteria:
1. Does it cover RECENT developments (within 72 hours if the task implies recency)?
2. Does it include specific risk factors or disruptions relevant to the query?
3. Does it contain enough named entities (companies, executives, figures) for a credible analysis?
4. If the data came from cache, is it fresh enough for this type of query (financial news moves fast)?

Respond ONLY with a valid JSON object — no preamble, no markdown fences:
{{
    "is_sufficient": true or false,
    "feedback": "Concise explanation of what is missing or stale. Empty string if sufficient.",
    "suggested_new_query": "Optimised 4-8 word Tavily search phrase if not sufficient. Empty string if sufficient.",
    "freshness_concern": true or false
}}
"""

        try:
            parsed, resp = _llm.invoke_json(
                user=critique_prompt,
                system="You are a strict financial research quality evaluator. Respond only in JSON.",
                max_tokens=512,
            )
        except (json.JSONDecodeError, ValueError) as e:
            # If JSON parsing fails, default to approved to avoid infinite loops
            print(f"     Critique JSON parse error: {e} — defaulting to APPROVED")
            return {"critique": "APPROVED", "critique_feedback": "Parse error.", "search_query": ""}

        cost = CostCalculator.calculate(resp.model_used, resp.input_tokens, resp.output_tokens)

        span["llm_used"]     = resp.model_used
        span["input_tokens"] = resp.input_tokens
        span["output_tokens"]= resp.output_tokens
        span["cost_usd"]     = cost

        is_sufficient = parsed.get("is_sufficient", True)
        feedback      = parsed.get("feedback", "")
        new_query     = parsed.get("suggested_new_query", "")
        freshness_ok  = not parsed.get("freshness_concern", False)

        verdict = "APPROVED" if (is_sufficient and freshness_ok) else "REJECTED"
        print(f"     Verdict: {verdict} | Freshness OK: {freshness_ok}")
        if verdict == "REJECTED":
            print(f"     Reason:  {feedback}")
            print(f"     New query: {new_query}")

        span["extra"] = {
            "critique_verdict":   verdict,
            "rejection_reason":   feedback,
            "freshness_concern":  parsed.get("freshness_concern", False),
            "suggested_query":    new_query,
            "loop_count":         loop,
        }

        # Accumulate cost into state totals
        ti, to, tc = CostCalculator.accumulate(
            state.get("total_input_tokens", 0),
            state.get("total_output_tokens", 0),
            state.get("total_cost_usd", 0.0),
            resp.input_tokens,
            resp.output_tokens,
            cost,
        )

    return {
        "critique":           verdict,
        "critique_feedback":  feedback,
        "search_query":       new_query if verdict == "REJECTED" else "",
        "llm_used":           resp.model_used,
        "fallback_triggered": resp.fallback_triggered,
        "total_input_tokens": ti,
        "total_output_tokens": to,
        "total_cost_usd":     tc,
    }


# ──────────────────────────────────────────────────────────────
# Node 4 — Synthesis
# ──────────────────────────────────────────────────────────────

def synthesis_node(state: AgentState) -> dict:
    """
    Generates the final market intelligence report and caches it to ChromaDB.
    On a cache hit, returns the stored report directly without calling the LLM.
    """
    tracer: Tracer = state["_tracer"]
    print("─── [4/4] SYNTHESISING FINAL REPORT ───")

    if state.get("cache_hit") and state.get("retrieved_docs"):
        cached_report = state["retrieved_docs"][0]
        print("     → Returning cached report (no LLM call)")
        tracer.finish(state)
        return {"final_output": cached_report}

    with tracer.node_span("synthesis") as span:
        context_text = " ".join(state.get("retrieved_docs", []))[:12000]

        synthesis_prompt = f"""
Based EXCLUSIVELY on the research context below, produce a comprehensive market intelligence report.

STRICT RULES:
- Only use facts, figures, dates, and events that appear explicitly in the RESEARCH CONTEXT.
- Do NOT supplement with your training knowledge, general market background, or inferred future events.
- If a fact is not in the context, omit it — do not fill gaps from memory.
- If the context is insufficient to populate a section, write "Insufficient data in sources." for that section.

ORIGINAL QUERY: {state["task"]}

RESEARCH CONTEXT:
{context_text}

Structure your report as follows:

## Executive Summary
2–3 sentence overview of the most important finding from the sources.

## Key Developments (last 72 hours)
Bullet-point breakdown of specific recent events, named entities, and data points from the sources.

## Bull Catalysts
What factors from the sources could drive positive price or sentiment movement?

## Bear Risks & Structural Concerns
What risks, disruptions, or uncertainties are present in the sources?

## Data Quality Note
Briefly note: how many sources were consulted, whether any data came from cache, and confidence level.

Be specific. Avoid vague language. Use only named companies, figures, and dates present in the context.
"""

        resp = _llm.invoke(
            user=synthesis_prompt,
            system="You are a senior market intelligence analyst producing institutional-grade research reports. You only report what is supported by the provided source material. You never supplement with your own knowledge or make inferences beyond what the sources state.",
            max_tokens=4096,
        )
        cost = CostCalculator.calculate(resp.model_used, resp.input_tokens, resp.output_tokens)

        span["llm_used"]      = resp.model_used
        span["input_tokens"]  = resp.input_tokens
        span["output_tokens"] = resp.output_tokens
        span["cost_usd"]      = cost
        span["extra"]         = {
            "cache_hit":       state.get("cache_hit", False),
            "docs_used":       len(state.get("retrieved_docs", [])),
            "critique_loops":  state.get("loop_count", 0),
        }

        # Only cache if critique genuinely approved — forced approvals (loop ceiling)
        # mean the data was stale; caching it would serve bad data on future hits.
        if state.get("critique") == "APPROVED" and state.get("loop_count", 0) < MAX_CRITIQUE_LOOPS:
            _vstore.store(
                texts=[resp.content],
                source="agent_synthesis",
                task=state["task"],
                confidence_score=1.0,
                llm_used=resp.model_used,
            )

    ti, to, tc = CostCalculator.accumulate(
        state.get("total_input_tokens", 0),
        state.get("total_output_tokens", 0),
        state.get("total_cost_usd", 0.0),
        resp.input_tokens,
        resp.output_tokens,
        cost,
    )

    # Write the full trace summary
    final_state = {**state, "total_input_tokens": ti, "total_output_tokens": to, "total_cost_usd": tc}
    tracer.finish(final_state)

    return {
        "final_output":       resp.content,
        "llm_used":           resp.model_used,
        "fallback_triggered": resp.fallback_triggered,
        "total_input_tokens": ti,
        "total_output_tokens": to,
        "total_cost_usd":     tc,
    }
