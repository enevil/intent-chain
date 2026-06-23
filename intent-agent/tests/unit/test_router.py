import pytest

from intent_agent.nodes.router import INTENT_TO_NODE, route_next
from intent_agent.state import AgentState


def make_state(intents: list, cursor: int) -> AgentState:
    return AgentState(user_query="test", detected_intents=intents, cursor=cursor)


def test_routes_to_first_intent():
    state = make_state(["search", "summarize"], 0)
    assert route_next(state) == "search_tool_handler"


def test_routes_to_second_intent():
    state = make_state(["search", "summarize"], 1)
    assert route_next(state) == "summarize_handler"


def test_routes_to_finalize_when_cursor_exhausted():
    state = make_state(["search", "summarize"], 2)
    assert route_next(state) == "finalize_node"


def test_routes_to_finalize_when_no_intents():
    state = make_state([], 0)
    assert route_next(state) == "finalize_node"


def test_routes_none_intent_to_fallback():
    state = make_state(["none"], 0)
    assert route_next(state) == "fallback_handler"


@pytest.mark.parametrize("intent,node", list(INTENT_TO_NODE.items()))
def test_all_intents_map_to_a_node(intent, node):
    state = make_state([intent], 0)
    assert route_next(state) == node
