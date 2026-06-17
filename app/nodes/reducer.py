import re
from pathlib import Path


def reducer_node(state: dict) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("Reducer called without a plan.")

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)

    safe_name = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in plan.blog_title)
    safe_name = re.sub(r"\s+", "_", safe_name.strip().lower()) or "blog"
    output_path = outputs_dir / f"{safe_name}.md"
    output_path.write_text(final_md, encoding="utf-8")

    return {"final": final_md}