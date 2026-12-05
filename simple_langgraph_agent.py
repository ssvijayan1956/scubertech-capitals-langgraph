"""
simple_langgraph_agent.py - Simple LangGraph demonstration with nodes, edges,
an LLM node (Groq / DeepSeek), and graph image generation.

Run:
    uv run simple_langgraph_agent.py
"""

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider


# 1. Define the shared State that flows through every node in the graph.
class AgentState(TypedDict):
    query: str
    cleaned_query: str
    llm_response: str
    final_output: str


# Initialize the LLM (uses Groq if GROQ_API_KEY is set, otherwise DeepSeek).
provider = which_provider()
if provider == "none":
    raise SystemExit("No API key found in .env. Set GROQ_API_KEY or DEEPSEEK_API_KEY.")

llm = get_model(temperature=0.2, max_tokens=200)


# 2. Define the Nodes (each node takes the current state and returns updated fields).
def prepare_input(state: AgentState) -> dict:
    """Plain Python node: normalizes the incoming user query."""
    print("[Node: prepare_input] Cleaning input query...")
    cleaned = " ".join(state["query"].strip().split())
    return {"cleaned_query": cleaned}


def call_llm(state: AgentState) -> dict:
    """LLM node: invokes the configured Groq or DeepSeek model."""
    print(f"[Node: call_llm] Invoking {provider} model...")
    prompt = (
        "Answer the following question concisely in 2-3 sentences:\n\n"
        f"{state['cleaned_query']}"
    )
    response = llm.invoke(prompt)
    return {"llm_response": response.content.strip()}


def format_output(state: AgentState) -> dict:
    """Plain Python node: formats the final agent output."""
    print("[Node: format_output] Formatting final response...")
    formatted = f"[{provider} Agent Answer]\n{state['llm_response']}"
    return {"final_output": formatted}


def build_agent_graph():
    """Construct and compile the StateGraph with nodes and directed edges."""
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("prepare_input", prepare_input)
    builder.add_node("call_llm", call_llm)
    builder.add_node("format_output", format_output)

    # Connect nodes with directed edges
    builder.add_edge(START, "prepare_input")
    builder.add_edge("prepare_input", "call_llm")
    builder.add_edge("call_llm", "format_output")
    builder.add_edge("format_output", END)

    return builder.compile()


def main():
    print("=" * 60)
    print("Simple LangGraph AI Agent")
    print(f"Active LLM Provider: {provider}")
    print("=" * 60)

    graph = build_agent_graph()

    # Generate and save the visual graph diagram as a PNG image
    image_filename = "simple_langgraph_agent.png"
    show(graph, "Simple LangGraph AI Agent", image_name=image_filename)

    # Execute the graph with an initial state
    initial_state: AgentState = {
        "query": "   What is LangGraph and why are nodes and edges useful for AI agents?   ",
        "cleaned_query": "",
        "llm_response": "",
        "final_output": "",
    }

    result = graph.invoke(initial_state)

    print("\n--- Execution Result ---")
    print("Original Query :", repr(result["query"]))
    print("Cleaned Query  :", result["cleaned_query"])
    print("\n" + result["final_output"])


if __name__ == "__main__":
    main()
