import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

from calculator import Operation, calculate

load_dotenv()


@tool
def calculator(operation: Operation, first: float, second: float) -> float:
    """Calculate the result of adding, subtracting, multiplying, or dividing two numbers."""
    return calculate(operation, first, second)


def main() -> None:
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise RuntimeError(
            "Google AI API key is missing. Copy .env.example to .env and add "
            "your GOOGLE_API_KEY."
        )

    model = ChatGoogleGenerativeAI(
        model=os.getenv("LANGCHAIN_MODEL", "gemini-3.5-flash-lite")
    )
    agent = create_agent(
        model=model,
        tools=[calculator],
        system_prompt=(
            "You are a friendly beginner math assistant. "
            "Use the calculator tool for arithmetic instead of calculating mentally."
        ),
    )
    print("Math agent ready. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(f"Agent: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
