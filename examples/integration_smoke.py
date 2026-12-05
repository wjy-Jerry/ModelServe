"""Exercise read-only checkouts of AgentForge and AgentGuard against a live gateway."""
import argparse
import json
import os
import sys
from pathlib import Path

from modelserve.sdk import ModelServe


def verify_forge(checkout, url, model, key):
    sys.path.insert(0, str(checkout))
    from app.adapters.openai_adapter import OpenAIAdapter
    from app.config import Settings

    adapter = OpenAIAdapter(Settings(openai_api_key=key or "local-only",
                                    openai_base_url=url.rstrip("/") + "/v1",
                                    design_model=model, llm_strict=True))
    reply = adapter.generate_text(system="Respond briefly.", user="Name one planet.")
    assert reply and adapter.provider_name == "openai-compatible"
    assert adapter.last_call_metadata.get("fallback_used") is not True
    return {"provider": adapter.provider_name, "answer": reply, "strict_mode": True}


def verify_guard(checkout, url, model, key):
    sys.path.insert(0, str(checkout))
    from agentguard.policy import Field, Policy, Rule, Session, Source, Tool
    from agentguard.runtime import AuditLog, Runtime

    with ModelServe(url, key) as client:
        def invoke(arguments, _deadline):
            reply = client.complete(arguments["model"],
                                    [{"role": "user", "content": arguments["prompt"]}],
                                    max_tokens=24, temperature=0)
            return reply["choices"][0]["message"]["content"]

        audit = AuditLog()
        runtime = Runtime(
            Policy([Rule("demo", "local-generation", "infer", model, frozenset({Source.USER}))]),
            {"infer": Tool({"model": Field(), "prompt": Field()}, invoke, "model")},
            audit=audit, tool_timeout=10,
        )
        session = Session("demo", "modelserve-smoke", "local-generation")
        args = {"model": model, "prompt": "Name a fruit."}
        accepted = runtime.invoke(session, "infer", args, Source.USER)
        rejected = runtime.invoke(session, "infer", args, Source.DOCUMENT)
        assert accepted.status == "allowed" and rejected.status == "denied", (accepted, rejected)
        return {"allow": accepted.status, "deny": rejected.status, "audit": audit.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["agentforge", "agentguard"])
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen-local")
    args = parser.parse_args()
    check = verify_forge if args.target == "agentforge" else verify_guard
    print(json.dumps(check(args.checkout.resolve(), args.url, args.model,
                           os.environ.get("MODELSERVE_API_KEY")), default=str))


if __name__ == "__main__":
    main()
