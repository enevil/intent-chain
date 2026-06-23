# Plan: Intent Detection & Dynamic Processing Chain Agent

## 0. Goal recap

Build a LangGraph agent that: detects one or more intents in a user request via LLM, dynamically
assembles a chain of handler nodes matching the intent order, executes the chain (each handler
consuming the previous handler's output), and returns a final answer compiled from all step
results. Handlers themselves are stubs — the deliverable is the **orchestration**, not the
handler logic.

---

## 1. Project structure

Scoped-down version of the general LangGraph app shape (no multi-agent subgraphs needed here;
`nodes/` split by responsibility since there are 5+ node types):

```
intent-agent/
├── src/
│   └── intent_agent/
│       ├── __init__.py
│       ├── graph.py            # builds + compiles the StateGraph (the "app")
│       ├── state.py            # AgentState (Pydantic model)
│       ├── config.py           # env/model config
│       ├── nodes/
│       │   ├── __init__.py
│       │   ├── intent_recognition.py   # intent_recognition_node
│       │   ├── router.py               # INTENT_TO_NODE map + route_next()
│       │   ├── handlers.py             # 4 stub handlers
│       │   └── finalize.py             # finalize_node
│       ├── prompts/
│       │   ├── __init__.py
│       │   └── intent_prompt.py
│       └── cli.py              # while-loop I/O entrypoint
├── tests/
│   ├── unit/
│   │   ├── test_router.py
│   │   ├── test_intent_recognition.py
│   │   └── test_handlers.py
│   └── integration/
│       └── test_chain_execution.py
├── .env.example
├── langgraph.json
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 2. State model (`state.py`)

Required fields are exactly what the spec lists. I'm adding two **internal bookkeeping fields**
beyond the spec — flagged explicitly, with rationale, rather than hidden:

```python
from pydantic import BaseModel, Field
from typing import Literal

Intent = Literal["search", "summarize", "sentiment", "none"]

class AgentState(BaseModel):
    # --- required by spec ---
    user_query: str
    detected_intents: list[Intent] = Field(default_factory=list)
    intermediate_result: str = ""
    final_answer: str = ""

    # --- internal additions, not in spec ---
    cursor: int = 0                                  # index of next intent to dispatch
    step_log: list[dict[str, str]] = Field(default_factory=list)  # {intent, output} per step
```

**Why the additions:**
- `cursor` — LangGraph state updates are merge-based, not in-place mutation. An integer index is
  the simplest reliable way for a router function to know "what's next" without popping a list.
- `step_log` — the spec asks for a final answer "compiled from the results of **all** steps."
  `intermediate_result` alone gets overwritten each step, so by the time `finalize_node` runs it
  only has the *last* handler's output. `step_log` preserves the full history.

---

## 3. Graph architecture — dynamic dispatch via conditional edges

**Chosen approach:** one statically-compiled graph containing *all four* handler nodes plus a
router function, reused across every CLI turn. The path actually taken through the graph (which
handlers fire, in what order) is decided **at runtime** by a router that reads `detected_intents`
— this is the standard LangGraph idiom for "build a chain based on classification."

**Alternative considered and rejected:** literally constructing a brand-new `StateGraph` per
request (only adding nodes for the detected intents) and compiling it on the fly. This is also
valid LangGraph, but it means recompiling on every turn and sits awkwardly with the spec's
explicit fixed first/last nodes (`intent_recognition_node` → ... → `finalize_node` as one
graph). Router-based dispatch satisfies "dynamically built chain" without the recompilation cost.

```mermaid
flowchart TD
    START --> IR[intent_recognition_node]
    IR -->|route_next| SH[search_tool_handler]
    IR -->|route_next| SU[summarize_handler]
    IR -->|route_next| SE[sentiment_handler]
    IR -->|route_next| FB[fallback_handler]
    IR -->|route_next, no intents| FIN[finalize_node]
    SH -->|route_next| SU
    SH -->|route_next| SE
    SH -->|route_next, done| FIN
    SU -->|route_next| SE
    SU -->|route_next, done| FIN
    SE -->|route_next, done| FIN
    FB -->|route_next| FIN
    FIN --> END
```

All edges shown are *possible* transitions wired at compile time; `route_next` picks exactly one
per invocation, based on `cursor` and `detected_intents`.

---

## 4. Node-by-node plan

### 4.1 `intent_recognition_node`
- LLM call with structured output forcing the `Literal` set — `IntentList(BaseModel): intents: list[Intent]`.
- Prompt: extract every relevant intent **in execution order**; `[]` → normalize to `["none"]`.

```python
def intent_recognition_node(state: AgentState) -> dict:
    result = structured_llm.invoke(INTENT_PROMPT.format(query=state.user_query))
    return {"detected_intents": result.intents or ["none"], "cursor": 0}
```

### 4.2 Router (`router.py`)
One function reused for *every* outgoing edge (from `intent_recognition_node` and from every
handler) — keeps the wiring uniform.

```python
INTENT_TO_NODE = {
    "search": "search_tool_handler",
    "summarize": "summarize_handler",
    "sentiment": "sentiment_handler",
    "none": "fallback_handler",
}

def route_next(state: AgentState) -> str:
    if state.cursor >= len(state.detected_intents):
        return "finalize_node"
    return INTENT_TO_NODE[state.detected_intents[state.cursor]]
```

### 4.3 Handlers (`handlers.py`) — stubs per spec
Each reads `intermediate_result` (or `user_query` if it's the first handler), writes a new
`intermediate_result`, appends to `step_log`, advances `cursor`:

```python
def _advance(state: AgentState, intent: str, output: str) -> dict:
    return {
        "intermediate_result": output,
        "step_log": state.step_log + [{"intent": intent, "output": output}],
        "cursor": state.cursor + 1,
    }

def search_tool_handler(state: AgentState) -> dict:
    query = state.intermediate_result or state.user_query
    output = f"[search stub] results for: {query}"   # no real web search — stub only
    return _advance(state, "search", output)

# summarize_handler, sentiment_handler follow the same shape with stubbed bodies.
# fallback_handler calls the LLM directly for a direct response, per spec.
```

No real search integration (e.g. Tavily) — all four handlers are plain stubs, consistent with
"no need to implement handlers." `search_tool_handler` just demonstrates the chaining mechanics.

### 4.4 `finalize_node`
Compiles `final_answer` from `step_log`, not just the last `intermediate_result`:

```python
def finalize_node(state: AgentState) -> dict:
    if state.detected_intents == ["none"]:
        return {"final_answer": state.intermediate_result}
    steps = "\n".join(f"- {s['intent']}: {s['output']}" for s in state.step_log)
    answer = finalize_llm.invoke(FINALIZE_PROMPT.format(query=state.user_query, steps=steps))
    return {"final_answer": answer}
```

---

## 5. Graph assembly (`graph.py`)

```python
graph = StateGraph(AgentState)
graph.add_node("intent_recognition_node", intent_recognition_node)
for name, fn in HANDLER_REGISTRY.items():       # the 4 stub handlers
    graph.add_node(name, fn)
graph.add_node("finalize_node", finalize_node)

route_map = {**INTENT_TO_NODE, "finalize_node": "finalize_node"}
graph.add_edge(START, "intent_recognition_node")
graph.add_conditional_edges("intent_recognition_node", route_next, route_map)
for name in INTENT_TO_NODE.values():
    graph.add_conditional_edges(name, route_next, route_map)
graph.add_edge("finalize_node", END)

app = graph.compile()
```

---

## 6. CLI (`cli.py`)

- `while True: text = input(...)`, build a **fresh** `AgentState(user_query=text)` each turn,
  `app.invoke(state)`, print `final_answer`.
- No checkpointer needed — a brand-new state object per turn satisfies "state is reset between
  requests" for free; no thread/session bookkeeping required.
- `exit` / `quit` to break.
- Run via `uv run python -m intent_agent.cli`.

---

## 7. Config, dependencies & tooling

- **Package/env management: `uv`**, not pip/venv. `uv` handles the virtualenv, lockfile,
  and dependency resolution from `pyproject.toml`.

  ```bash
  uv init intent-agent        # scaffolds pyproject.toml
  cd intent-agent
  uv add langgraph langchain-openai pydantic python-dotenv
  uv add --dev pytest pytest-mock
  ```

  This produces `pyproject.toml` (dependency declarations) + `uv.lock` (pinned, reproducible
  resolution — commit both). No `requirements.txt`, no manual `venv`/`pip install` steps.

- **LLM provider: OpenRouter**, not OpenAI directly. OpenRouter exposes an OpenAI-compatible API,
  so no separate LangChain integration package is needed — use `langchain-openai`'s `ChatOpenAI`
  pointed at OpenRouter's base URL:

  ```python
  from langchain_openai import ChatOpenAI

  llm = ChatOpenAI(
      model="openai/gpt-4o-mini",          # any OpenRouter-supported model id
      base_url="https://openrouter.ai/api/v1",
      api_key=settings.OPENROUTER_API_KEY,
  )
  structured_llm = llm.with_structured_output(IntentList)
  ```

  Model id is just a config value (`config.py`), so switching models later (Claude, Llama, etc.
  via OpenRouter) is a one-line change.

- `config.py`: load `OPENROUTER_API_KEY` + model name from env.
- `.env.example`:
  ```
  OPENROUTER_API_KEY=sk-or-...
  OPENROUTER_MODEL=openai/gpt-4o-mini
  ```
- **Running things with `uv`** (no manual venv activation needed):
  ```bash
  uv run python -m intent_agent.cli     # run the CLI
  uv run pytest                         # run tests
  uv run langgraph dev                  # optional: Studio/dev server
  ```
- `langgraph.json`: `graphs` → `./src/intent_agent/graph.py:app`. Not required for a CLI-only
  run, but cheap to include and unlocks `langgraph dev` / Studio for visual debugging later.

---

## 8. Testing plan

- **Unit:** `route_next` across cursor/intents combinations; `intent_recognition_node` with a
  mocked structured-output LLM; each handler stub in isolation (plain dict in → dict out).
- **Integration:** full `app.invoke()` for:
  1. Multi-intent — `"Find the latest news about nuclear power and summarize it in Russian."` →
     confirms `detected_intents == ["search", "summarize"]`, `step_log` has 2 entries in that order.
  2. No-intent query → routes straight to `fallback_handler` → `finalize_node`.
  3. Single-intent query (e.g. `sentiment` only).

---

## 9. Notes & assumptions

- **Strictly sequential chain.** Following the spec's example (`search → summarize`), the chain is
  linear — no fan-out/parallel branches, even if multiple intents are logically independent
  (e.g., `sentiment` doesn't actually need `search`'s output). Matches what's specified; revisit
  if real workloads need parallel intents.
- **Duplicate intents** are not disallowed — `cursor` iterates `detected_intents` as given, so
  `["search", "search", "summarize"]` would just run search twice. Fine for the spec as written.
- **Open question:** directives embedded in the query (e.g. *"...in Russian"*) aren't captured by
  the `Literal` intent list itself. Since handlers are stubs, this isn't solved here — flagging
  it as a known gap if/when handlers get real implementations (could extend the intent schema with
  per-intent params, or have each handler parse directives from `user_query` itself).

---

## 10. Implementation checklist

- [ ] Scaffold project with `uv init` + `uv add` (generates `pyproject.toml`, `uv.lock`); add `.env.example`, folder tree
- [ ] `state.py` — `AgentState`
- [ ] `prompts/intent_prompt.py` + structured-output schema
- [ ] `nodes/intent_recognition.py`
- [ ] `nodes/router.py` (`INTENT_TO_NODE`, `route_next`)
- [ ] `nodes/handlers.py` (4 stub handlers)
- [ ] `nodes/finalize.py`
- [ ] `graph.py` — wire nodes/edges, compile
- [ ] `cli.py` — I/O loop
- [ ] Unit tests (router + intent recognition, mocked LLM)
- [ ] Integration test for the worked example (search → summarize)
- [ ] `README.md` with setup + run instructions