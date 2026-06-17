from langchain_ollama import ChatOllama

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.7
)

def worker(payload):

    task = payload["task"]
    topic = payload["topic"]

    response = llm.invoke(
        [
            SystemMessage(
                content=
                "Write one markdown section."
            ),
            HumanMessage(
                content=f"""
                Topic: {topic}

                Section:
                {task.title}

                Brief:
                {task.brief}

                Return only markdown.
                """
            )
        ]
    )

    return {
        "sections": [response.content]
    }