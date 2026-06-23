from unittest.mock import MagicMock

from intent_agent.prompts.intent_prompt import IntentList
from intent_agent.state import AgentState


def test_intent_recognition_returns_detected_intents(mocker):
    mock_result = IntentList(intents=["search", "summarize"])
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_result

    mocker.patch(
        "intent_agent.nodes.intent_recognition._get_structured_llm",
        return_value=mock_llm,
    )

    from intent_agent.nodes.intent_recognition import intent_recognition_node

    state = AgentState(user_query="find and summarize AI news")
    result = intent_recognition_node(state)

    assert result["detected_intents"] == ["search", "summarize"]
    assert result["cursor"] == 0


def test_intent_recognition_defaults_to_none_on_empty(mocker):
    mock_result = IntentList(intents=[])
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_result

    mocker.patch(
        "intent_agent.nodes.intent_recognition._get_structured_llm",
        return_value=mock_llm,
    )

    from intent_agent.nodes.intent_recognition import intent_recognition_node

    state = AgentState(user_query="hmm")
    result = intent_recognition_node(state)

    assert result["detected_intents"] == ["none"]
    assert result["cursor"] == 0
