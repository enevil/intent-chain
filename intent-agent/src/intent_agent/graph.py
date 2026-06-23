from langgraph.graph import StateGraph, START, END
from intent_agent.state import AgentState
from intent_agent.nodes.intent_recognition import intent_recognition_node
from intent_agent.nodes.router import INTENT_TO_NODE, route_next
from intent_agent.nodes.handlers import HANDLER_REGISTRY
from intent_agent.nodes.finalize import finalize_node

graph = StateGraph(AgentState)

graph.add_node("intent_recognition_node", intent_recognition_node)
for name, fn in HANDLER_REGISTRY.items():
    graph.add_node(name, fn)
graph.add_node("finalize_node", finalize_node)

route_map = {v: v for v in INTENT_TO_NODE.values()}
route_map["finalize_node"] = "finalize_node"

graph.add_edge(START, "intent_recognition_node")
graph.add_conditional_edges("intent_recognition_node", route_next, route_map)
for name in INTENT_TO_NODE.values():
    graph.add_conditional_edges(name, route_next, route_map)
graph.add_edge("finalize_node", END)

app = graph.compile()
