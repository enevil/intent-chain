from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from intent_agent.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL
from intent_agent.state import AgentState


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=SecretStr(OPENROUTER_API_KEY),
    )


def _advance(state: AgentState, intent: str, output: str) -> dict[str, Any]:
    return {
        "intermediate_result": output,
        "step_log": state.step_log + [{"intent": intent, "output": output}],
        "cursor": state.cursor + 1,
    }


def search_tool_handler(state: AgentState) -> dict[str, Any]:
    query = state.intermediate_result or state.user_query
    output = f"[search stub] results for: {query}"
    return _advance(state, "search", output)


def summarize_handler(state: AgentState) -> dict[str, Any]:
    text = state.intermediate_result or state.user_query
    output = f"[summarize stub] summary of: {text}"
    return _advance(state, "summarize", output)


def sentiment_handler(state: AgentState) -> dict[str, Any]:
    text = state.intermediate_result or state.user_query
    output = f"[sentiment stub] sentiment of: {text}"
    return _advance(state, "sentiment", output)


def fallback_handler(state: AgentState) -> dict[str, Any]:
    response = _get_llm().invoke(state.user_query)
    output = str(response.content)
    return _advance(state, "none", output)


HANDLER_REGISTRY: dict[str, Callable[[AgentState], dict[str, Any]]] = {
    "search_tool_handler": search_tool_handler,
    "summarize_handler": summarize_handler,
    "sentiment_handler": sentiment_handler,
    "fallback_handler": fallback_handler,
}
