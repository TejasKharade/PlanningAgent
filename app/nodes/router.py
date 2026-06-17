import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.schemas import RouterDecision

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.2,
    format="json",
)


def _safe_json_loads(raw_text: str) -> dict:
    text = raw_text.strip()

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    text = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
    return json.loads(text)


def _heuristic_router(topic: str) -> dict:
    topic_l = topic.lower()

    open_book_markers = [
        "latest", "this week", "weekly", "news", "today", "recent", "update",
        "updates", "release", "pricing", "policy", "regulation", "ranking",
        "benchmark", "funding", "launch",
    ]
    hybrid_markers = [
        "best", "compare", "comparison", "tools", "model", "framework",
        "library", "api", "how to", "tutorial", "guide", "recent", "current",
    ]

    if any(marker in topic_l for marker in open_book_markers):
        return {
            "needs_research": True,
            "mode": "open_book",
            "reason": "Topic appears time-sensitive or news-oriented.",
            "queries": [
                f"{topic} latest updates",
                f"{topic} official announcements",
                f"{topic} news and release notes",
            ],
            "max_results_per_query": 5,
        }

    if any(marker in topic_l for marker in hybrid_markers):
        return {
            "needs_research": True,
            "mode": "hybrid",
            "reason": "Topic benefits from current examples or tooling context.",
            "queries": [
                f"{topic} official documentation",
                f"{topic} recent developments",
                f"{topic} best practices",
            ],
            "max_results_per_query": 5,
        }

    return {
        "needs_research": False,
        "mode": "closed_book",
        "reason": "Topic appears evergreen and concept-driven.",
        "queries": [],
        "max_results_per_query": 5,
    }


ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Return ONLY valid JSON.

Schema:
{
  "needs_research": true,
  "mode": "closed_book|hybrid|open_book",
  "reason": "short explanation",
  "queries": ["...", "..."],
  "max_results_per_query": 5
}

Decide whether web research is needed BEFORE planning.
- closed_book: evergreen, concept-driven topics.
- hybrid: evergreen but benefits from up-to-date examples/tools/models.
- open_book: volatile topics such as weekly roundups, latest news, pricing, policy, or regulation.
"""

def router_node(state: dict) -> dict:
    try:
        response = llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM),
                HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
            ]
        )
        decision = RouterDecision.model_validate(_safe_json_loads(response.content))
    except Exception:
        decision = RouterDecision.model_validate(_heuristic_router(state["topic"]))

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }


def route_next(state: dict) -> str:
    return "research" if state["needs_research"] else "orchestrator"