"""
Search Providers
────────────────
Unified interface for web search backends.

Both functions return the same structure so nodes.py can dispatch
to either without any further changes.
"""

from __future__ import annotations

import os
import time
from typing import TypedDict

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_community.tools.tavily_search import TavilySearchResults

from config import TAVILY_API_KEY, TAVILY_MAX_RESULTS, TAVILY_SEARCH_DEPTH

os.environ.setdefault("TAVILY_API_KEY", TAVILY_API_KEY)

_tavily = TavilySearchResults(
    max_results=TAVILY_MAX_RESULTS,
    search_depth=TAVILY_SEARCH_DEPTH,
    topic="news",
    include_raw_content=True,
)

_DDG_FETCH_CANDIDATES  = 20   # DDG returns up to this many candidates; we keep best max_results
_DDG_MIN_CONTENT_LEN   = 150  # discard fetched pages with less than this many chars
_DDG_FETCH_TIMEOUT     = 6    # seconds per HTTP request
_DDG_RELEVANCE_TERMS   = 1    # minimum query words that must appear in content
                               # (DDG pre-filters by topic so 1 is sufficient)
_DDG_FETCH_DELAY       = 0.3  # seconds between fetches to avoid rate limiting
_DDG_USER_AGENT        = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


class SearchResult(TypedDict):
    content: str
    url: str
    title: str


# ── Tavily ─────────────────────────────────────────────────────

def search_tavily(query: str, max_results: int = TAVILY_MAX_RESULTS) -> list[SearchResult]:
    """Calls Tavily and returns full article content."""
    raw = _tavily.invoke({"query": query})
    return [
        SearchResult(
            content=r.get("content", ""),
            url=r.get("url", ""),
            title=r.get("title", ""),
        )
        for r in raw
        if r.get("content")
    ][:max_results]


# ── DuckDuckGo ─────────────────────────────────────────────────

def _fetch_article(url: str) -> str:
    """Fetches a URL and extracts readable article text via BeautifulSoup."""
    try:
        resp = httpx.get(
            url,
            timeout=_DDG_FETCH_TIMEOUT,
            headers={"User-Agent": _DDG_USER_AGENT},
            follow_redirects=True,
        )
        resp.raise_for_status()
    except Exception:
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    # Prefer article/main body; fall back to all paragraphs
    body = soup.find("article") or soup.find("main") or soup
    paragraphs = body.find_all("p")
    text = " ".join(p.get_text(separator=" ", strip=True) for p in paragraphs)
    return text.strip()


def _is_relevant(text: str, query: str, min_terms: int = _DDG_RELEVANCE_TERMS) -> bool:
    """
    Returns True if at least `min_terms` distinct query words appear in the text.
    Prevents off-topic pages (marketing sites, unrelated domains) from passing through.
    """
    text_lower  = text.lower()
    query_words = [w for w in query.lower().split() if len(w) > 3]  # skip short stop words
    if not query_words:
        return True
    matches = sum(1 for w in query_words if w in text_lower)
    return matches >= min(min_terms, len(query_words))


def search_duckduckgo(query: str, max_results: int = TAVILY_MAX_RESULTS) -> list[SearchResult]:
    """
    Searches DuckDuckGo for up to _DDG_FETCH_CANDIDATES results, fetches full article
    text from each URL, and returns the best `max_results`.

    Strategy (per candidate):
      1. Try fetching full article text from the URL
      2. If fetch succeeds and content is relevant → use full text
      3. If fetch fails/irrelevant → fall back to DDG's own snippet
      4. Always include the snippet as a guaranteed floor — DDG pre-filters by topic,
         so snippets are almost always on-point even when the page itself blocks access
    """
    with DDGS() as ddgs:
        raw = list(ddgs.text(query, max_results=_DDG_FETCH_CANDIDATES))

    results: list[SearchResult] = []
    for item in raw:
        url     = item.get("href", "")
        title   = item.get("title", "")
        snippet = item.get("body", "")
        if not url:
            continue

        fetched = _fetch_article(url)
        time.sleep(_DDG_FETCH_DELAY)  # avoid rate limiting

        if len(fetched) >= _DDG_MIN_CONTENT_LEN and _is_relevant(fetched, query):
            content = fetched
        elif snippet:
            # Snippet is DDG's own relevance-ranked summary — always trust it
            content = snippet
        else:
            continue

        results.append(SearchResult(content=content, url=url, title=title))
        if len(results) >= max_results:
            break

    return results
