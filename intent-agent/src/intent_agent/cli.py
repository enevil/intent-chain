from intent_agent.graph import app
from intent_agent.state import AgentState


def main() -> None:
    print("Intent Agent ready. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        state = AgentState(user_query=text)
        result = app.invoke(state)
        print(f"\nAgent: {result['final_answer']}\n")


if __name__ == "__main__":
    main()
