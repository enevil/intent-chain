from typing import Literal

from pydantic import BaseModel

Intent = Literal["search", "summarize", "sentiment", "none"]


class IntentList(BaseModel):
    intents: list[Intent]


INTENT_PROMPT = """\
You are an intent classifier. Given a user query, extract every intent present \
and return them as a list in the order they should be executed.

Valid intents:
- search      : the user wants to find or look up information
- summarize   : the user wants content condensed or summarized
- sentiment   : the user wants sentiment / tone analysis
- none        : no recognizable intent (use only when nothing else fits)

Rules:
- Return each relevant intent exactly once (or more if the query requires it twice).
- Order them by natural execution order (e.g. search before summarize).
- If no intent fits, return ["none"].

User query: {query}
"""
