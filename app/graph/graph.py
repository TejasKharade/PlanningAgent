from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from app.graph.state import State

from app.nodes.orchestrator import orchestrator
from app.nodes.worker import worker
from app.nodes.reducer import reducer


def fanout(state):

    return [
        Send(
            "worker",
            {
                "task": task,
                "topic": state["topic"],
                "plan": state["plan"]
            }
        )

        for task in state["plan"].tasks
    ]


builder = StateGraph(State)

builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("reducer", reducer)

builder.add_edge(START, "orchestrator")

builder.add_conditional_edges(
    "orchestrator",
    fanout,
    ["worker"]
)

builder.add_edge("worker", "reducer")

builder.add_edge("reducer", END)

graph = builder.compile()