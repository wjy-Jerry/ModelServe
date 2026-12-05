"""Run the gateway or send an inference request."""
import argparse
import json
import os

import uvicorn

from .config import Settings
from .gateway import create_app
from .sdk import ModelServe


def main():
    parser = argparse.ArgumentParser(prog="modelserve")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--config", default="config/local.json")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    chat = commands.add_parser("chat")
    chat.add_argument("prompt")
    chat.add_argument("--model", default="qwen-local")
    chat.add_argument("--url", default="http://127.0.0.1:8000")
    chat.add_argument("--max-tokens", type=int, default=64)
    chat.add_argument("--stream", action="store_true")
    options = parser.parse_args()
    if options.command == "serve":
        uvicorn.run(create_app(Settings.load(options.config)), host=options.host, port=options.port)
        return
    messages = [{"role": "user", "content": options.prompt}]
    with ModelServe(options.url, os.getenv("MODELSERVE_API_KEY")) as client:
        if options.stream:
            for event in client.stream(options.model, messages, max_tokens=options.max_tokens):
                for choice in event.get("choices", []):
                    print(choice.get("delta", {}).get("content") or "", end="", flush=True)
            print()
        else:
            print(json.dumps(client.complete(options.model, messages, max_tokens=options.max_tokens),
                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
