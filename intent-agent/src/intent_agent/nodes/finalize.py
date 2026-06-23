from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from intent_agent.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL
from intent_agent.state import AgentState

_FINALIZE_PROMPT = """\
The user asked: {query}

The following processing steps were completed:
{steps}

Based on these results, write a clear, concise final answer for the user.
"""


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=SecretStr(OPENROUTER_API_KEY),
    )


def finalize_node(state: AgentState) -> dict[str, Any]:
    if state.detected_intents == ["none"]:
        return {"final_answer": state.intermediate_result}

    steps = "\n".join(f"- {s['intent']}: {s['output']}" for s in state.step_log)
    response = _get_llm().invoke(_FINALIZE_PROMPT.format(query=state.user_query, steps=steps))
    return {"final_answer": response.content}
