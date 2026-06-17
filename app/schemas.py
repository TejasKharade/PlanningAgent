from pydantic import BaseModel, Field
from typing import List

class Task(BaseModel):
    id: int

    title: str

    brief: str = Field(
        ...,
        description="What to cover"
    )

class Plan(BaseModel):
    blog_title: str

    tasks: List[Task]