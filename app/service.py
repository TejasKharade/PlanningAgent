from datetime import date

from app.graph.graph import app


def generate_blog(topic: str):

    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": date.today().isoformat(),
            "recency_days": 7,
            "sections": [],
            "final": "",
        }
    )

    return out["final"]