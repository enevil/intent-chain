from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from intent_agent.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL
from intent_agent.prompts.intent_prompt import INTENT_PROMPT, IntentList
from intent_agent.state import AgentState


@lru_cache(maxsize=1)
def _get_structured_llm() -> Any:
    llm = ChatOpenAI(
        model=OPENROUTER_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=SecretStr(OPENROUTER_API_KEY),
    )
    return llm.with_structured_output(IntentList)


def intent_recognition_node(state: AgentState) -> dict[str, Any]:
    result: IntentList = _get_structured_llm().invoke(INTENT_PROMPT.format(query=state.user_query))
    intents = result.intents if result.intents else ["none"]
    return {"detected_intents": intents, "cursor": 0}
