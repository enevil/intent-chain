from intent_agent.state import AgentState

INTENT_TO_NODE: dict[str, str] = {
    "search": "search_tool_handler",
    "summarize": "summarize_handler",
    "sentiment": "sentiment_handler",
    "none": "fallback_handler",
}


def route_next(state: AgentState) -> str:
    if state.cursor >= len(state.detected_intents):
        return "finalize_node"
    return INTENT_TO_NODE[state.detected_intents[state.cursor]]
