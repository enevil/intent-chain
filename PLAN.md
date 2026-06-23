# Implementation Plan: LangGraph Dynamic Intent Agent

## Overview

A Python CLI agent that uses LangGraph to detect intents in a user query and dynamically build + execute a handler chain based on those intents.

---

## Project Structure

```
langgraph/
├── TASK.md
├── PLAN.md
├── pyproject.toml          # or requirements.txt
├── .env                    # API keys (ANTHROPIC_API_KEY, TAVILY_API_KEY)
└── src/
    ├── __init__.py
    ├── state.py            # Pydantic state model
    ├── nodes/
    │   ├── __init__.py
    │   ├── intent_recognition.py   # intent_recognition_node
    │   ├── handlers.py             # search, summarize, sentiment, fallback stubs
    │   └── finalize.py             # finalize_node
    ├── graph.py            # dynamic graph builder
    └── main.py             # CLI entry point
```

---

## 1. State Model (`state.py`)

```python
class AgentState(BaseModel):
    user_query: str
    detected_intents: list[str] = []
    intermediate_result: str = ""
    final_answer: str = ""
```

Use `StateGraph(AgentState)` as the graph type.

---

## 2. Intent Recognition Node (`nodes/intent_recognition.py`)

- Calls LLM with a structured output prompt
- Output schema: `list[Literal["search", "summarize", "sentiment", "none"]]`
- Deduplicates and orders intents (search before summarize, etc.)
- Writes `detected_intents` into state

**Intent ordering rule:** `search` → `summarize` → `sentiment` → `none` (fallback only when list is empty)

---

## 3. Handler Nodes (`nodes/handlers.py`)

Each handler is a stub node that reads `intermediate_result` from state and writes an updated value back. Handlers are not required to be fully implemented.

| Intent    | Node function           | Tool                  |
|-----------|-------------------------|-----------------------|
| search    | `search_tool_handler`   | TavilySearchResults   |
| summarize | `summarize_handler`     | LLM call (stub)       |
| sentiment | `sentiment_handler`     | LLM call (stub)       |
| none      | `fallback_handler`      | Direct LLM response   |

All handlers share the same signature: `(state: AgentState) -> dict`.

---

## 4. Finalize Node (`nodes/finalize.py`)

- Reads `intermediate_result` from state
- Writes it into `final_answer`
- Optionally formats or wraps the result

---

## 5. Dynamic Graph Builder (`graph.py`)

**Key design decision:** The graph is built and compiled **per request**, since the node sequence depends on detected intents (which are only known after the first node runs).

**Two-phase execution:**

```
Phase 1 (static compile-once graph):
  START → intent_recognition_node → END
  → returns detected_intents from state

Phase 2 (dynamic compile-per-request graph):
  START → handler_1 → handler_2 → ... → finalize_node → END
  → built from detected_intents list
```

```python
INTENT_TO_HANDLER: dict[str, Callable] = {
    "search":    search_tool_handler,
    "summarize": summarize_handler,
    "sentiment": sentiment_handler,
    "none":      fallback_handler,
}

def build_handler_graph(intents: list[str]) -> CompiledGraph:
    builder = StateGraph(AgentState)
    nodes = [INTENT_TO_HANDLER[i] for i in intents] + [finalize_node]
    # add nodes and chain edges sequentially
    ...
    return builder.compile()
```

**Alternative considered:** Single pre-compiled graph with conditional edges routing through all possible nodes based on state. Rejected because it doesn't align with the task's explicit requirement to "form a sequence of nodes" dynamically.

---

## 6. Execution Flow (`graph.py`)

```
run_agent(user_query: str) -> str:
  1. Run intent_graph with {user_query, intermediate_result=""}
  2. Extract detected_intents from result state
  3. Build handler_graph from detected_intents
  4. Run handler_graph with full state from step 1
  5. Return final_answer
```

---

## 7. CLI Entry Point (`main.py`)

```python
while True:
    query = input("You: ").strip()
    if query.lower() in ("exit", "quit"):
        break
    try:
        answer = run_agent(query)
        print(f"Agent: {answer}\n")
    except Exception as e:
        print(f"Error: {e}\n")
```

State is reset between requests (fresh `AgentState` per call).

---

## 8. Dependencies

Managed with `uv`. Initialize with:

```bash
uv init
uv add langgraph langchain-anthropic langchain-community pydantic python-dotenv
```

This produces a `pyproject.toml` + `uv.lock`. Run the project with `uv run python src/main.py`.

---

## 9. Error Handling

- Wrap LLM calls in try/except; fall back to `["none"]` if intent detection fails
- Wrap each handler node; on exception set `intermediate_result` to an error message and continue chain
- Validate that all detected intents map to known handlers before building the graph
- Graceful CLI exit on KeyboardInterrupt

---

## Implementation Order

1. `state.py` — Pydantic model
2. `nodes/handlers.py` — stub nodes
3. `nodes/finalize.py`
4. `nodes/intent_recognition.py` — LLM + structured output
5. `graph.py` — two-phase graph builder + `run_agent()`
6. `main.py` — CLI loop
7. `pyproject.toml` (via `uv init` + `uv add`) + `.env.example`
