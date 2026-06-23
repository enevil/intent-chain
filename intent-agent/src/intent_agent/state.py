from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["search", "summarize", "sentiment", "none"]


class AgentState(BaseModel):
    user_query: str
    detected_intents: list[Intent] = Field(default_factory=list)
    intermediate_result: str = ""
    final_answer: str = ""
    cursor: int = 0
    step_log: list[dict[str, str]] = Field(default_factory=list)
