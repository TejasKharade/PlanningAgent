import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.schemas import EvidenceItem, Plan, Task

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.3,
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


def _normalize_bullets(bullets):
    cleaned = []
    for bullet in bullets or []:
        bullet = str(bullet).strip()
        if bullet.startswith("- "):
            bullet = bullet[2:].strip()
        elif bullet.startswith("• "):
            bullet = bullet[2:].strip()
        if bullet:
            cleaned.append(bullet)
    return cleaned


def _normalize_title(raw_title: str) -> str:
    title = str(raw_title or "").strip()
    if not title:
        return "Section"
    title = title.replace("_", " ").replace("-", " ")
    title = re.sub(r"\s+", " ", title)
    return title[:1].upper() + title[1:]


def _fallback_tasks(topic: str, mode: str, blog_kind: str, evidence: list[EvidenceItem]) -> list[Task]:
    topic_label = topic.strip() or "the topic"
    has_evidence = bool(evidence)

    if blog_kind == "news_roundup":
        specs = [
            ("What changed", f"Summarize the most important recent developments around {topic_label}."),
            ("Why it matters", f"Explain why these changes matter for developers and users interested in {topic_label}."),
            ("Evidence and context", "Pull together the strongest supporting signals from the provided sources."),
            ("Risks and caveats", "Call out uncertainty, missing context, and what should be verified before acting."),
            ("Takeaways", "End with practical implications and what to watch next."),
        ]
    elif mode == "hybrid":
        specs = [
            ("Introduction", f"Frame {topic_label} and explain why it matters right now."),
            ("Core concepts", "Define the essential terminology and ideas clearly."),
            ("Current tools and examples", "Use fresh examples or tools when evidence is available."),
            ("Edge cases and trade-offs", "Cover failure modes, limits, and performance considerations."),
            ("Practical checklist", "Give the reader concrete next steps they can apply."),
            ("Conclusion", "Summarize the main lessons and where to go next."),
        ]
    else:
        specs = [
            ("Introduction", f"Frame {topic_label} and explain the core problem."),
            ("Core idea", "Explain the central concept in simple but accurate terms."),
            ("How it works", "Walk through the mechanism step by step."),
            ("Implementation example", "Show a minimal example or code sketch."),
            ("Common mistakes", "Highlight pitfalls and how to avoid them."),
            ("Conclusion", "Summarize the main ideas and next steps."),
        ]

    tasks: list[Task] = []
    for idx, (title, goal) in enumerate(specs[:6], start=1):
        tasks.append(
            Task(
                id=idx,
                title=title,
                goal=goal,
                bullets=[
                    f"Explain the key point of {title.lower()} in the context of {topic_label}.",
                    f"Add one concrete example or step relevant to {topic_label}.",
                    f"State one caveat, edge case, or practical takeaway for {topic_label}.",
                ],
                target_words=180 if title.lower() != "implementation example" else 260,
                tags=[mode, "fallback"],
                requires_research=mode != "closed_book" or has_evidence,
                requires_citations=mode != "closed_book" and has_evidence,
                requires_code=title.lower() in {"implementation example", "current tools and examples"},
            )
        )
    return tasks


def _normalize_plan(raw_plan: dict, topic: str, mode: str, evidence: list[EvidenceItem]) -> Plan:
    blog_title = str(raw_plan.get("blog_title") or topic or "Generated Blog").strip()
    audience = str(raw_plan.get("audience") or "developers").strip()
    tone = str(raw_plan.get("tone") or "practical").strip()
    blog_kind = str(raw_plan.get("blog_kind") or ("news_roundup" if mode == "open_book" else "explainer")).strip()

    if mode == "open_book":
        blog_kind = "news_roundup"

    constraints = [str(c).strip() for c in raw_plan.get("constraints", []) if str(c).strip()]
    section_items = raw_plan.get("tasks") or raw_plan.get("sections") or []
    tasks: list[Task] = []

    allowed_kinds = {"explainer", "tutorial", "news_roundup", "comparison", "system_design"}
    if blog_kind not in allowed_kinds:
        blog_kind = "explainer"

    for idx, sec in enumerate(section_items, start=1):
        if not isinstance(sec, dict):
            continue

        raw_title = sec.get("title") or sec.get("section_title") or sec.get("section_type") or f"Section {idx}"
        title = _normalize_title(raw_title)
        goal = str(sec.get("goal") or f"Cover {title}").strip()
        bullets = _normalize_bullets(sec.get("bullets", []))
        if len(bullets) < 3:
            bullets.extend(
                [
                    f"Add one concrete example related to {title}.",
                    f"Explain one edge case or failure mode for {title}.",
                    f"Close with a practical takeaway for {title}.",
                ]
            )
        bullets = bullets[:6]

        target_words = sec.get("target_words", sec.get("target_word_count", 200))
        try:
            target_words = int(target_words)
        except Exception:
            target_words = 200

        tasks.append(
            Task(
                id=idx,
                title=title,
                goal=goal,
                bullets=bullets,
                target_words=target_words,
                tags=[str(t).strip() for t in sec.get("tags", []) if str(t).strip()],
                requires_research=bool(sec.get("requires_research", mode != "closed_book")),
                requires_citations=bool(sec.get("requires_citations", mode != "closed_book" and bool(evidence))),
                requires_code=bool(sec.get("requires_code", False)),
            )
        )

    if len(tasks) < 5:
        existing_titles = {t.title.lower() for t in tasks}
        for extra in _fallback_tasks(topic, mode, blog_kind, evidence):
            if extra.title.lower() not in existing_titles:
                tasks.append(extra)
            if len(tasks) >= 5:
                break

    tasks = tasks[:9]

    if not any(t.requires_code for t in tasks):
        for t in tasks:
            if any(k in t.title.lower() for k in ("implementation", "example", "examples", "how it works", "code")):
                t.requires_code = True
                break
        else:
            tasks[0].requires_code = True

    if mode != "closed_book":
        for t in tasks:
            t.requires_research = True
            t.requires_citations = True

    return Plan(
        blog_title=blog_title,
        audience=audience,
        tone=tone,
        blog_kind=blog_kind,
        constraints=constraints,
        tasks=tasks,
    )


ORCH_SYSTEM = """You are a senior technical writer and developer advocate.

Return ONLY valid JSON.

Schema:
{
  "blog_title": "string",
  "audience": "string",
  "tone": "string",
  "blog_kind": "explainer|tutorial|news_roundup|comparison|system_design",
  "constraints": ["..."],
  "sections": [
    {
      "title": "string",
      "goal": "string",
      "bullets": ["...", "...", "..."],
      "target_word_count": 200,
      "tags": ["..."],
      "requires_research": false,
      "requires_citations": false,
      "requires_code": false
    }
  ]
}

Hard requirements:
- Create 5–9 sections.
- Each section must be concrete, specific, and non-overlapping.
- At least one section should be code-heavy or example-heavy.
- Include one section that covers common mistakes, edge cases, or failure modes.
- If mode=open_book, blog_kind must be news_roundup and the plan must summarize events and implications, not teach a tutorial.
- Use evidence only for fresh claims.
- No markdown fences, no commentary, no LaTeX, no extra text.
"""

def orchestrator_node(state: dict) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = [EvidenceItem(**e) if isinstance(e, dict) else e for e in (state.get("evidence") or [])]

    try:
        response = llm.invoke(
            [
                SystemMessage(content=ORCH_SYSTEM),
                HumanMessage(
                    content=(
                        f"Topic: {state['topic']}\n"
                        f"Mode: {mode}\n"
                        f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n\n"
                        f"Evidence (use only for fresh claims):\n"
                        f"{json.dumps([e.model_dump() for e in evidence[:12]], ensure_ascii=False, indent=2)}"
                    )
                ),
            ]
        )
        raw_plan = _safe_json_loads(response.content)
    except Exception:
        raw_plan = {}

    plan = _normalize_plan(raw_plan, state["topic"], mode, evidence)

    if mode == "open_book":
        plan.blog_kind = "news_roundup"

    return {"plan": plan}