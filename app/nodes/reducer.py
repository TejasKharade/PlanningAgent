from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

review_llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.2
)

def reducer(state):

    title = state["plan"].blog_title

    body = "\n\n".join(state["sections"])

    draft_blog = f"# {title}\n\n{body}"

    reviewed_blog = review_llm.invoke(
        [
            SystemMessage(
                content="""
You are an expert blog editor.

Improve:
- grammar
- flow
- transitions
- readability

Return the complete improved blog.
"""
            ),
            HumanMessage(
                content=draft_blog
            )
        ]
    ).content

    return {
        "final": reviewed_blog
    }