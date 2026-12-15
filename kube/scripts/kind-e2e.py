"""Exercise actual Pods and Kubernetes resources in a dedicated kind cluster."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time

import httpx


def kubectl(namespace, *args):
    return subprocess.check_output(["kubectl", "-n", namespace, *args], text=True, timeout=140)


def read(namespace, resource, name):
    return json.loads(kubectl(namespace, "get", resource, name, "-o", "json"))


async def eventually(check, limit=50):
    elapsed = time.monotonic()
    while time.monotonic() - elapsed < limit:
        result = await asyncio.to_thread(check)
        if result:
            return result
        await asyncio.sleep(.25)
    raise RuntimeError("expected transition was not observed")


def payload(*, delay=0, stream=False):
    return {"model": "fixture", "messages": [{"role": "user", "content": "local E2E"}],
            "max_tokens": 8, "stream": stream, "fixture": {"delay_ms": delay}}


async def run(args):
    namespace = args.namespace
    context = kubectl(namespace, "config", "current-context").strip()
    if not context.startswith("kind-"):
        raise RuntimeError("This test mutates resources in a disposable kind cluster")
    args.out.mkdir(exist_ok=True, parents=True)
    evidence = []

    def record(name, **details):
        evidence.append({"case": name, **details})
        (args.out / "e2e.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(name, details, flush=True)

    def pods():
        result = kubectl(namespace, "get", "pods", "-l", "inference.modelserve.io/model=fixture", "-o", "json")
        return {item["metadata"]["name"]: item["spec"].get("nodeName") for item in json.loads(result)["items"]
                if not item["metadata"].get("deletionTimestamp")
                and any(condition["type"] == "Ready" and condition["status"] == "True"
                       for condition in item.get("status", {}).get("conditions", []))}

    def scaling(desired):
        status = read(namespace, "modeldeployment", "fixture")["status"]
        return (status.get("desiredReplicas", 0), status.get("readyReplicas", 0)) == (desired, desired)

    path = args.url + "/v1/chat/completions"
    async with httpx.AsyncClient(timeout=12, trust_env=False) as http:
        ok = await http.post(path, json=payload())
        assert ok.status_code == 200, ok.text
        original = await eventually(pods)
        assert len(original) >= 2
        generation = read(namespace, "deployment", "fixture")["metadata"]["generation"]
        model = read(namespace, "modeldeployment", "fixture")
        cmd = model["spec"]["args"] + ["--delay-ms", "12"]
        patch = {"spec": {"args": cmd}}
        kubectl(namespace, "patch", "modeldeployment", "fixture", "--type=merge", "-p", json.dumps(patch))
        await eventually(lambda: read(namespace, "deployment", "fixture")["metadata"]["generation"] > generation)
        kubectl(namespace, "rollout", "status", "deployment/fixture", "--timeout=90s")
        def replaced():
            current = pods()
            return current if len(current) == len(original) and not (set(current) & set(original)) else None

        after = await eventually(replaced)
        record("rolling_update", before=original, after=after)

        victim = sorted(after)[0]
        began = time.monotonic()
        kubectl(namespace, "delete", "pod", victim, "--grace-period=0", "--force", "--wait=false")
        status = []
        while time.monotonic() - began < 35:
            reply = await http.post(path, json=payload())
            status.append(reply.status_code)
            current = await asyncio.to_thread(pods)
            if len(current) >= len(after) and victim not in current:
                break
            await asyncio.sleep(.25)
        assert 200 in status and len(current) >= len(after) and victim not in current
        record("pod_kill", replacement_s=time.monotonic() - began, responses=status, replacement_pods=current)

        timeout = await http.post(path, json=payload(delay=4600))
        assert timeout.status_code == 504, (timeout.status_code, timeout.text)
        assert (await http.post(path, json=payload())).status_code == 200
        record("worker_timeout", timeout_status=timeout.status_code, recovered=True)

        async with http.stream("POST", path, json=payload(stream=True)) as stream:
            assert stream.status_code == 200
            first = await anext(stream.aiter_lines())
            assert first.startswith("data:")
        assert (await http.post(path, json=payload())).status_code == 200
        record("stream_cancel", got_frame=True, subsequent_request="ok")

        kubectl(namespace, "patch", "modeldeployment", "fixture", "--type=merge", "-p", '{"spec":{"replicas":1}}')
        await eventually(lambda: scaling(1))
        cfg = {"spec": {"autoscaling": {"minReplicas": 1, "maxReplicas": 3, "ttftMillis": 200,
                                        "targetQueue": 1, "downscaleSeconds": 10}}}
        kubectl(namespace, "patch", "inferenceservice", "fixture", "--type=merge", "-p", json.dumps(cfg))
        start = time.monotonic()
        load_statuses = Counter()

        async def load():
            await asyncio.gather(*(load_client() for _ in range(10)))

        async def load_client():
            while time.monotonic() - start < 13:
                reply = await http.post(path, json=payload(delay=450))
                load_statuses[reply.status_code] += 1
                await asyncio.sleep(.025)

        pressure = asyncio.create_task(load())
        peak = 1
        while not pressure.done():
            state = await asyncio.to_thread(read, namespace, "modeldeployment", "fixture")
            peak = max(peak, state["status"].get("desiredReplicas", 1))
            await asyncio.sleep(.3)
        await pressure
        assert load_statuses[200] and set(load_statuses) <= {200, 429, 503}, load_statuses
        assert peak >= 2, "sustained queue pressure failed to scale up"
        await eventually(lambda: scaling(1), limit=62)
        record("autoscale", start_replicas=1, peak_replicas=peak, final_replicas=1,
               shrink_after_pressure_s=time.monotonic()-start-13, load_statuses=load_statuses)
        kubectl(namespace, "patch", "inferenceservice", "fixture", "--type=merge", "-p",
                '{"spec":{"autoscaling":null}}')
        kubectl(namespace, "patch", "modeldeployment", "fixture", "--type=merge", "-p",
                json.dumps({"spec": {"replicas": len(original)}}))
        await eventually(lambda: scaling(len(original)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--namespace", default=os.environ.get("NAMESPACE", "modelserve"))
    cli.add_argument("--url", default="http://127.0.0.1:18180")
    cli.add_argument("--out", type=Path, required=True)
    asyncio.run(run(cli.parse_args()))
