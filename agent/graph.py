"""
Graph
─────
Builds and compiles the LangGraph StateGraph.

Flow:
  check_cache
      │
      ├── (cache hit + NOT stale) ──────────────────────────> synthesis
      │
      └── (cache miss or stale) ──> tavily_search
                                         │
                                    critique_results
                                         │
                                ┌────────┴────────┐
                           REJECTED            APPROVED
                                │                  │
                         tavily_search          synthesis
                         (loop, max 3)              │
                                                   END
"""

from __future__ import annotations

import uuid
from typing import Literal

from langgraph.graph import END, StateGraph

from agent.nodes import (
    check_vector_db_node,
    critique_node,
    synthesis_node,
    web_search_node,
)
from agent.state import AgentState
from config import MAX_CRITIQUE_LOOPS
from tracing.tracer import Tracer


# ──────────────────────────────────────────────
# Routing functions (conditional edges)
# ──────────────────────────────────────────────

def route_after_cache(state: AgentState) -> Literal["tavily_search", "synthesis"]:
    """
    If we have a valid, fresh cache hit we go straight to synthesis.
    Otherwise we run a fresh Tavily search.
    The critique node will later decide if the cache data is truly stale.
    """
    if state.get("cache_hit") and state.get("cache_similarity_score", 0) >= 0.82:
        print("     → Cache hit is strong — skipping Tavily, routing directly to synthesis")
        return "synthesis"
    return "tavily_search"


def route_after_critique(state: AgentState) -> Literal["tavily_search", "synthesis"]:
    """
    Routes based on the critique verdict.
    Loops back to search if REJECTED (and under the loop limit).
    """
    if state.get("critique") == "APPROVED":
        return "synthesis"
    if state.get("loop_count", 0) >= MAX_CRITIQUE_LOOPS:
        print("     → Loop ceiling hit — forcing synthesis")
        return "synthesis"
    return "tavily_search"


# ──────────────────────────────────────────────
# Graph builder
# ──────────────────────────────────────────────

def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("check_cache",      check_vector_db_node)
    workflow.add_node("tavily_search",    web_search_node)
    workflow.add_node("critique_results", critique_node)
    workflow.add_node("synthesis",        synthesis_node)

    workflow.set_entry_point("check_cache")

    # Cache → short-circuit to synthesis on a strong hit, otherwise Tavily
    workflow.add_conditional_edges(
        "check_cache",
        route_after_cache,
        {
            "tavily_search": "tavily_search",
            "synthesis":     "synthesis",
        },
    )

    # Tavily → always critique
    workflow.add_edge("tavily_search", "critique_results")

    # Critique → conditional: loop back or synthesise
    workflow.add_conditional_edges(
        "critique_results",
        route_after_critique,
        {
            "tavily_search": "tavily_search",
            "synthesis":     "synthesis",
        },
    )

    workflow.add_edge("synthesis", END)

    return workflow.compile()


# ──────────────────────────────────────────────
# Public run function (used by FastAPI)
# ──────────────────────────────────────────────

def run_agent(task: str, search_provider: str = "tavily", bypass_cache: bool = False) -> dict:
    """
    Executes the full agent pipeline for a given task string.
    Returns the final AgentState dict.

    Args:
        task:            The user's query.
        search_provider: "tavily" (default) or "duckduckgo".
        bypass_cache:    If True, skips the vector DB cache (used for compare runs).
    """
    run_id  = str(uuid.uuid4())[:8]
    tracer  = Tracer(run_id=run_id, task=task)
    app     = build_graph()

    initial_state: AgentState = {
        "task":                  task,
        "run_id":                run_id,
        "search_query":          "",
        "retrieved_docs":        [],
        "source_metadata":       [],
        "cache_hit":             False,
        "cache_similarity_score": 0.0,
        "critique":              "",
        "critique_feedback":     "",
        "loop_count":            0,
        "llm_used":              "",
        "fallback_triggered":    False,
        "tavily_queries":        [],
        "tavily_results_counts": [],
        "node_traces":           [],
        "total_input_tokens":    0,
        "total_output_tokens":   0,
        "total_cost_usd":        0.0,
        "final_output":          "",
        "search_provider":       search_provider,
        "_bypass_cache":         bypass_cache,
        "_tracer":               tracer,
    }

    config = {"recursion_limit": 25}
    final  = app.invoke(initial_state, config)
    return final
