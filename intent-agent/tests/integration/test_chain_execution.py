"""
Integration tests — full app.invoke() with LLMs mocked out.
"""

from unittest.mock import MagicMock

from intent_agent.prompts.intent_prompt import IntentList
from intent_agent.state import AgentState


def _mock_structured_llm(intents: list):
    m = MagicMock()
    m.invoke.return_value = IntentList(intents=intents)
    return m


def _mock_llm(content: str = "final answer"):
    m = MagicMock()
    resp = MagicMock()
    resp.content = content
    m.invoke.return_value = resp
    return m


def test_multi_intent_search_then_summarize(mocker):
    mocker.patch(
        "intent_agent.nodes.intent_recognition._get_structured_llm",
        return_value=_mock_structured_llm(["search", "summarize"]),
    )
    mocker.patch(
        "intent_agent.nodes.finalize._get_llm",
        return_value=_mock_llm("Here is your summary."),
    )

    from intent_agent.graph import app

    result = app.invoke(
        AgentState(user_query="Find the latest news about nuclear power and summarize it.")
    )

    assert result["detected_intents"] == ["search", "summarize"]
    assert len(result["step_log"]) == 2
    assert result["step_log"][0]["intent"] == "search"
    assert result["step_log"][1]["intent"] == "summarize"
    assert result["final_answer"] == "Here is your summary."


def test_no_intent_routes_to_fallback(mocker):
    mocker.patch(
        "intent_agent.nodes.intent_recognition._get_structured_llm",
        return_value=_mock_structured_llm([]),
    )
    mocker.patch(
        "intent_agent.nodes.handlers._get_llm",
        return_value=_mock_llm("I don't know what you mean."),
    )

    from intent_agent.graph import app

    result = app.invoke(AgentState(user_query="asdf"))

    assert result["detected_intents"] == ["none"]
    assert result["step_log"][0]["intent"] == "none"
    assert result["final_answer"] == "I don't know what you mean."


def test_single_sentiment_intent(mocker):
    mocker.patch(
        "intent_agent.nodes.intent_recognition._get_structured_llm",
        return_value=_mock_structured_llm(["sentiment"]),
    )
    mocker.patch(
        "intent_agent.nodes.finalize._get_llm",
        return_value=_mock_llm("Positive tone."),
    )

    from intent_agent.graph import app

    result = app.invoke(AgentState(user_query="Is this review positive?"))

    assert result["detected_intents"] == ["sentiment"]
    assert len(result["step_log"]) == 1
    assert result["step_log"][0]["intent"] == "sentiment"
    assert result["final_answer"] == "Positive tone."
