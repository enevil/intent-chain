# Intent Agent

A LangGraph agent that detects one or more intents in a user request, dynamically assembles a processing chain matching the detected intent order, executes the chain (each handler consuming the previous one's output), and returns a compiled final answer.

## Architecture

```
START → intent_recognition_node ──route_next──► [search | summarize | sentiment | fallback]
                                                        │ (repeats via route_next)
                                                        ▼
                                                 finalize_node → END
```

The graph is compiled once with all handler nodes present. `route_next` reads `cursor` + `detected_intents` at runtime to decide which node fires next, advancing until `cursor` exhausts the intent list and routes to `finalize_node`.

## Setup

1. Copy `.env.example` to `.env` and fill in your OpenRouter API key:
   ```
   OPENROUTER_API_KEY=sk-or-...
   OPENROUTER_MODEL=openai/gpt-4o-mini   # any OpenRouter-supported model
   ```

2. Install dependencies (requires [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   ```

## Running

```bash
uv run python -m intent_agent.cli
```

Type a query and press Enter. The agent will detect intents, chain the handlers, and print the final answer. Type `exit` or `quit` to stop.

## Testing

```bash
uv run pytest -v
```

All tests mock LLM calls — no API key required.

## Optional: LangGraph Studio / dev server

```bash
uv run langgraph dev
```

Requires the `langgraph-cli` package (add with `uv add --dev langgraph-cli`).
