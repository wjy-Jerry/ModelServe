"""Exercise two live gateways and a synthetic tenant through the API."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
import uuid

import httpx

PROMPT = {"model": "qwen-local", "messages": [{"role": "user", "content": "What is 2 + 3? Reply only 5."}],
          "temperature": 0, "max_tokens": 8, "ignore_eos": True}


def call(url, key, payload=None, idem=None):
    started = time.perf_counter()
    headers = {"Authorization": f"Bearer {key}"}
    if idem:
        headers["Idempotency-Key"] = idem
    with httpx.Client(base_url=url, trust_env=False, timeout=15, headers=headers) as client:
        if payload:
            response = client.post("/v1/chat/completions", json=payload)
        else:
            response = client.get("/readyz")
    try:
        data = response.json()
    except ValueError:
        data = {"non_json_body": response.text[:300]}
    return {"status": response.status_code, "instance": response.headers.get("x-modelserve-instance"),
            "replayed": response.headers.get("x-idempotency-replayed") == "true",
            "queue_ms": response.headers.get("x-modelserve-queue-ms"),
            "wall_ms": (time.perf_counter()-started)*1000, "response": data}


def stream(url, key):
    with httpx.Client(base_url=url, trust_env=False, timeout=15,
                      headers={"Authorization": f"Bearer {key}"}) as client:
        with client.stream("POST", "/v1/chat/completions", json={**PROMPT, "stream": True}) as reply:
            reply.raise_for_status()
            events = [line[6:] for line in reply.iter_lines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    assert any(json.loads(event).get("usage", {}).get("completion_tokens")
               for event in events[:-1] if json.loads(event).get("usage"))
    return {"instance": reply.headers["x-modelserve-instance"], "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", default="http://127.0.0.1:18081")
    parser.add_argument("--b", default="http://127.0.0.1:18082")
    parser.add_argument("--proxy", default="http://127.0.0.1:18080")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["normal", "failover", "replay", "redis-down", "quota",
                                           "rate", "pressure"],
                        default="normal")
    parser.add_argument("--idem", default="modelserve-v02-stable-smoke")
    key = os.environ.get("MODELSERVE_API_KEY")
    args = parser.parse_args()
    if not key:
        parser.error("Set MODELSERVE_API_KEY for an isolated synthetic tenant")
    result = {}
    if args.mode == "normal":
        ready = [call(url, key) for url in [args.a, args.b]]
        assert all(row["status"] == 200 for row in ready), ready
        idem = uuid.uuid4().hex
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(call, url, key, PROMPT, idem)
                       for url in [args.a, args.b] * 4]
            concurrent_calls = [future.result() for future in futures]
        originals = [row for row in concurrent_calls if row["status"] == 200 and not row["replayed"]]
        assert len(originals) == 1 and all(row["status"] in (200, 409) for row in concurrent_calls)
        initial = call(args.a, key, PROMPT, args.idem)
        replay = call(args.b, key, PROMPT, args.idem)
        changed = call(args.b, key, {**PROMPT, "max_tokens": 7}, args.idem)
        assert initial["response"] == replay["response"] and replay["replayed"] and changed["status"] == 409
        rounds = [call(args.proxy, key, PROMPT) for _ in range(6)]
        assert {row["instance"] for row in rounds if row["status"] == 200} == {"gateway-a", "gateway-b"}
        result = {"readiness": ready, "concurrent_same_key": concurrent_calls, "initial": initial,
                  "replay": replay, "mismatched_payload": changed, "load_balancing": rounds,
                  "stream": stream(args.proxy, key)}
    elif args.mode == "failover":
        rounds = []
        started = time.perf_counter()
        while time.perf_counter() - started < 20:
            try:
                rounds.append(call(args.proxy, key, PROMPT))
            except httpx.HTTPError as exc:
                rounds.append({"status": None, "error": type(exc).__name__})
            window = rounds[-4:]
            if len(window) == 4 and all(row["status"] == 200 for row in window):
                if len({row["instance"] for row in window}) == 1:
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Proxy did not stabilize after losing one gateway: {rounds}")
        result = {"attempts": rounds, "verification_wall_ms": (time.perf_counter()-started)*1000}
    elif args.mode == "replay":
        rounds = [call(url, key, PROMPT, args.idem) for url in [args.a, args.b]]
        assert all(row["status"] == 200 and row["replayed"] for row in rounds)
        assert rounds[0]["response"] == rounds[1]["response"]
        result = {"durable_replay": rounds}
    elif args.mode == "redis-down":
        request = call(args.a, key, PROMPT)
        ready = call(args.b, key)
        assert request["status"] == ready["status"] == 503 and not ready["response"]["distributed_state"]
        result = {"request": request, "readyz": ready}
    elif args.mode == "pressure":
        with concurrent.futures.ThreadPoolExecutor(max_workers=40) as pool:
            payload = {**PROMPT, "max_tokens": 192}
            pending = [pool.submit(call, url, key, payload) for url in [args.a, args.b] * 20]
            rows = [{k: v for k, v in f.result().items() if k != "response"} for f in pending]
        assert any(row["status"] == 200 for row in rows)
        assert any(row["status"] in (503, 504) for row in rows)
        result = {"results": rows, "successful": sum(row["status"] == 200 for row in rows),
                  "rejected_full": sum(row["status"] == 503 for row in rows),
                  "timed_out_waiting": sum(row["status"] == 504 for row in rows)}
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            payload = {**PROMPT, "max_tokens": 1} if args.mode == "rate" else PROMPT
            targets = [args.a, args.b] * (32 if args.mode == "rate" else 1)
            rows = list(pool.map(lambda url: call(url, key, payload), targets))
        result = {"results": rows, "allowed": sum(row["status"] == 200 for row in rows),
                  "rejected": sum(row["status"] == 429 for row in rows)}
        expected = (60, 4) if args.mode == "rate" else (1, 1)
        assert (result["allowed"], result["rejected"]) == expected, result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.mode, "passed")


if __name__ == "__main__":
    main()
