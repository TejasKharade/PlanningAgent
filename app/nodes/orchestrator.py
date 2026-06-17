import json

from langchain_ollama import ChatOllama

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.schemas import Plan

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.3
)

def orchestrator(state):

    response = llm.invoke(
        [
            SystemMessage(
                content="""
                Create a blog plan.

                Return ONLY valid JSON.

                {
                  "blog_title":"",
                  "tasks":[
                    {
                      "id":1,
                      "title":"",
                      "brief":""
                    }
                  ]
                }
                """
            ),
            HumanMessage(
                content=f"Topic: {state['topic']}"
            )
        ]
    )

    plan = Plan.model_validate_json(
        response.content
    )

    return {
        "plan": plan
    }
