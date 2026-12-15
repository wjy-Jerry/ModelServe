"""Verify real CUDA streaming and the existing shared gateway during Kubernetes store outages."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from uuid import uuid4

import httpx


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--namespace", default="modelserve-gpu")
    cli.add_argument("--url", default="http://127.0.0.1:18181")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    def k(*words):
        return subprocess.check_output(["kubectl", "-n", args.namespace, *words], text=True, timeout=190)

    if not k("config", "current-context").strip().startswith("kind-"):
        raise RuntimeError("Use a disposable kind cluster")

    def payload(stream):
        return {"model": "qwen", "messages": [{"role": "user", "content": "List three primary colors briefly."}],
                "max_tokens": 16, "temperature": 0, "stream": stream, "return_token_ids": True,
                "ignore_eos": True, **({"stream_options": {"include_usage": True}} if stream else {})}

    with httpx.Client(base_url=args.url, timeout=15, trust_env=False) as http:
        profiles = []
        for _ in range(3):
            start = time.perf_counter()
            frames, frame_times, token_times = [], [], []
            first = usage = None
            with http.stream("POST", "/v1/chat/completions", json=payload(True)) as response:
                response.raise_for_status()
                instance = response.headers.get("x-modelserve-instance")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    text = line[5:].strip()
                    if text == "[DONE]":
                        frames.append(text)
                        frame_times.append((time.perf_counter() - start) * 1000)
                        break
                    value = json.loads(text)
                    mark = time.perf_counter() - start
                    frames.append(value)
                    frame_times.append(mark * 1000)
                    assert "error" not in value, value
                    usage = value.get("usage") or usage
                    for choice in value.get("choices", []):
                        if (choice.get("delta") or {}).get("content") and first is None:
                            first = mark
                        token_ids = choice.get("token_ids") or []
                        if len(token_ids) == 1:
                            token_times.append(mark)
            assert frames[-1] == "[DONE]" and first is not None and usage["completion_tokens"] == 16
            profiles.append({"ttft_ms": first*1000, "duration_ms": (time.perf_counter()-start)*1000,
                             "instance": instance, "usage": usage, "raw": frames, "frame_elapsed_ms": frame_times,
                             "singleton_token_events": len(token_times),
                             "tpot_ms": (token_times[-1]-token_times[0])*1000/15
                             if len(token_times)==16 else None})
        (args.out / "cuda-streaming.json").write_text(json.dumps(profiles, indent=2)+"\n", encoding="utf-8")

        # Generate while both stores are healthy, then prove durable replay.
        key = {"Idempotency-Key": uuid4().hex}
        healthy = http.post("/v1/chat/completions", json=payload(False), headers=key)
        healthy.raise_for_status()
        events = []
        for name in ("postgres", "redis"):
            target = f"statefulset/modelserve-{name}"
            k("scale", target, "--replicas=0")
            try:
                k("wait", "--for=delete", f"pod/modelserve-{name}-0", "--timeout=85s")
                responded = {"liveness": http.get("/healthz").status_code,
                             "readiness": http.get("/readyz").status_code,
                             "request": http.post("/v1/chat/completions", json=payload(False)).status_code}
                assert responded == {"liveness": 200, "readiness": 503, "request": 503}, responded
            finally:
                began = time.perf_counter()
                k("scale", target, "--replicas=1")
                k("rollout", "status", target, "--timeout=100s")
            for _ in range(30):
                if http.get("/readyz").status_code == 200:
                    break
                time.sleep(.3)
            else:
                raise RuntimeError(f"gateway failed to recover after {name}")
            replay = http.post("/v1/chat/completions", json=payload(False), headers=key)
            assert replay.status_code == 200 and replay.headers.get("x-idempotency-replayed") == "true"
            assert replay.json() == healthy.json()
            events.append({"store":name, "during_outage":responded, "recovered_s":time.perf_counter()-began,
                           "durable_replay":True})
            (args.out / "store-faults.json").write_text(json.dumps(events,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
