"""Check SDK replay, cancellation, health, and metrics against a real gateway."""
import argparse
import json
import os
import time
from pathlib import Path

from modelserve.sdk import ModelServe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    messages = [{"role": "user", "content": "What is 2 + 3? Answer with only the number."}]
    with ModelServe(args.url, os.getenv("MODELSERVE_API_KEY")) as sdk:
        health = sdk.http.get("/readyz")
        health.raise_for_status()
        model = sdk.models()[0]["id"]
        payload = {"model": model, "messages": messages, "max_tokens": 16, "temperature": 0}
        headers = {"Idempotency-Key": f"live-smoke-{time.time_ns()}"}
        first = sdk.http.post("/v1/chat/completions", json=payload, headers=headers)
        first.raise_for_status()
        replay = sdk.http.post("/v1/chat/completions", json=payload, headers=headers)
        replay.raise_for_status()
        assert replay.headers["x-idempotency-replayed"] == "true" and first.json() == replay.json()
        with sdk.http.stream("POST", "/v1/chat/completions", json={
            "model": model, "stream": True, "max_tokens": 512,
            "messages": [{"role": "user", "content": "Count from one to one hundred."}],
            "ignore_eos": True,
        }) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: {") and any(
                    choice.get("delta", {}).get("content")
                    for choice in json.loads(line[6:]).get("choices", [])
                ):
                    break
            else:
                raise RuntimeError("No delta arrived before disconnect")
        for attempt in range(20):
            metrics = sdk.http.get("/metrics").text
            if f'modelserve_active{{model="{model}"}} 0.0' in metrics:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Disconnected stream did not release its admission slot")
        oversized = sdk.http.post("/v1/chat/completions", json={
            **payload, "messages": [{"role": "user", "content": " repeated language" * 6000}],
        })
        assert oversized.status_code == 400, oversized.text
        observed = {
            "readyz": health.json(), "registered_model": model,
            "answer": first.json()["choices"][0]["message"]["content"],
            "usage": first.json()["usage"], "idempotent_replay": True,
            "disconnect_released_slot": True, "oversized_prompt_status": oversized.status_code,
            "metrics": [line for line in metrics.splitlines()
                        if line.startswith(("modelserve_requests_total", "modelserve_tokens_total",
                                            "modelserve_active", "modelserve_waiting"))],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(observed, indent=2), encoding="utf-8")
    print(json.dumps(observed))


if __name__ == "__main__":
    main()
