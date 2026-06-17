from datetime import date, timedelta
from typing import List, Optional

from langchain_community.tools.tavily_search import TavilySearchResults

from app.schemas import EvidenceItem


def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not query.strip():
        return []

    try:
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
    except Exception:
        return []

    if isinstance(results, dict):
        items = results.get("results", []) or results.get("data", []) or []
    elif isinstance(results, list):
        items = results
    else:
        items = []

    normalized: List[dict] = []
    for r in items:
        if not isinstance(r, dict):
            continue
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


def research_node(state: dict) -> dict:
    queries = [q for q in (state.get("queries") or []) if q.strip()][:10]
    if not queries:
        return {"evidence": []}

    raw_results: List[dict] = []
    for q in queries:
        raw_results.extend(_tavily_search(q, max_results=6))

    dedup: dict[str, EvidenceItem] = {}
    for r in raw_results:
        url = str(r.get("url") or "").strip()
        if not url:
            continue
        dedup[url] = EvidenceItem(
            title=str(r.get("title") or "").strip() or url,
            url=url,
            published_at=str(r.get("published_at") or "").strip() or None,
            snippet=str(r.get("snippet") or "").strip() or None,
            source=str(r.get("source") or "").strip() or None,
        )

    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        fresh = []
        for e in evidence:
            d = _iso_to_date(e.published_at)
            if d and d >= cutoff:
                fresh.append(e)
        if fresh:
            evidence = fresh

    return {"evidence": evidence}