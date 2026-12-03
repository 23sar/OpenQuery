"""Web search utilities for Open Query Platform."""

import re
from typing import List, Dict, Tuple
import requests


WEB_INTENT_KEYWORDS = (
    "latest",
    "current",
    "today",
    "yesterday",
    "news",
    "weather",
    "price",
    "stock",
    "score",
    "live",
    "recent",
    "search the web",
    "search web",
    "look up online",
    "online",
    "who won",
    "who is the current",
    "2025",
    "2026",
)


def _strip_html(text: str) -> str:
    """Remove simple HTML tags from search snippets."""
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _search_wikipedia_fallback(query: str, max_results: int = 5) -> List[Dict]:
    """Fallback to Wikipedia search API when primary web search returns no results."""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results,
            },
            headers={"User-Agent": "OpenQueryPlatform/1.0"},
            timeout=8,
        )
        resp.raise_for_status()
        items = resp.json().get("query", {}).get("search", [])
        results = []
        for item in items:
            title = item.get("title", "").strip()
            if not title:
                continue
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            results.append({
                "title": title,
                "url": url,
                "snippet": _strip_html(item.get("snippet", "")),
            })
        return results
    except Exception:
        return []


def search_web(query: str, max_results: int = 5) -> List[Dict]:
    """
    Search the web using ddgs (multi-backend), falling back to Wikipedia API.

    Returns a list of dicts with 'title', 'url', and 'snippet' keys.
    """
    try:
        from ddgs import DDGS

        raw = DDGS().text(query, max_results=max_results, backend="auto")
        results = []
        for item in raw or []:
            title = (item.get("title") or "").strip()
            url = (item.get("href") or item.get("url") or "").strip()
            snippet = (item.get("body") or item.get("snippet") or "").strip()
            if title or snippet:
                results.append({
                    "title": title or url,
                    "url": url,
                    "snippet": snippet,
                })
        if results:
            return results
    except Exception as e:
        print(f"Primary web search failed ({e}), trying Wikipedia fallback...")

    return _search_wikipedia_fallback(query, max_results=max_results)


def should_search_web(
    query: str,
    doc_chunks: List[Tuple[Dict, float]],
    mode: str = "auto",
) -> bool:
    """Decide whether to run a live web search for this query."""
    if mode == "web" or mode == "both":
        return True
    if mode == "docs":
        return False

    # Auto mode: search web if no docs matched strongly or query asks for live info
    if not doc_chunks:
        return True

    q_lower = query.lower()
    if any(kw in q_lower for kw in WEB_INTENT_KEYWORDS):
        return True

    best_score = max(score for _, score in doc_chunks)
    return best_score < 0.35
