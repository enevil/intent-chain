from intent_agent.nodes.handlers import (
    search_tool_handler,
    sentiment_handler,
    summarize_handler,
)
from intent_agent.state import AgentState


def base_state(**kwargs) -> AgentState:
    defaults = dict(user_query="original query", detected_intents=["search"], cursor=0)
    defaults.update(kwargs)
    return AgentState(**defaults)


def test_search_uses_user_query_when_no_intermediate():
    state = base_state()
    result = search_tool_handler(state)
    assert "original query" in result["intermediate_result"]
    assert result["cursor"] == 1
    assert result["step_log"][0]["intent"] == "search"


def test_search_uses_intermediate_result_when_present():
    state = base_state(intermediate_result="prior output")
    result = search_tool_handler(state)
    assert "prior output" in result["intermediate_result"]


def test_summarize_stub_output():
    state = base_state(intermediate_result="some text")
    result = summarize_handler(state)
    assert "summarize stub" in result["intermediate_result"]
    assert result["step_log"][0]["intent"] == "summarize"


def test_sentiment_stub_output():
    state = base_state(intermediate_result="some text")
    result = sentiment_handler(state)
    assert "sentiment stub" in result["intermediate_result"]
    assert result["step_log"][0]["intent"] == "sentiment"


def test_handlers_append_to_existing_step_log():
    existing_log = [{"intent": "search", "output": "search results"}]
    state = base_state(
        detected_intents=["search", "summarize"],
        cursor=1,
        intermediate_result="search results",
        step_log=existing_log,
    )
    result = summarize_handler(state)
    assert len(result["step_log"]) == 2
    assert result["step_log"][1]["intent"] == "summarize"
