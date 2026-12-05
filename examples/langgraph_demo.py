"""Run a two-node local LangGraph workflow through ModelServe."""
import argparse
import json
import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from modelserve.sdk import ModelServe


class State(TypedDict):
    question: str
    answer: str
    summary: str


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("question", nargs="?", default="What is continuous batching in LLM serving?")
    args = parser.parse_args()

    with ModelServe(args.url, os.getenv("MODELSERVE_API_KEY")) as client:
        def ask(prompt):
            reply = client.complete(args.model, [{"role": "user", "content": prompt}],
                                    max_tokens=70, temperature=0)
            return reply["choices"][0]["message"]["content"]

        graph = StateGraph(State)
        graph.add_node("answer", lambda state: {"answer": ask(state["question"])})
        graph.add_node("summarize", lambda state: {
            "summary": ask("Summarize in one sentence:\n" + state["answer"])
        })
        graph.add_edge(START, "answer")
        graph.add_edge("answer", "summarize")
        graph.add_edge("summarize", END)
        print(json.dumps(graph.compile().invoke({"question": args.question}), ensure_ascii=False))


if __name__ == "__main__":
    main()
