"""Measure a fixed Agent trace and compare nonpreemptive dispatch policies."""
import argparse
import asyncio
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import httpx
from prometheus_client.parser import text_string_to_metric_families

from modelserve.admission import Admission
from modelserve.compare import Adapter, observe, summarize, trial
from modelserve.gpu import sample_gpu, smi_command

COUNTERS = {"vllm:prefix_cache_queries", "vllm:prefix_cache_hits", "vllm:num_preemptions",
            "vllm:prompt_tokens", "vllm:generation_tokens"}


def metrics(text):
    result = {}
    for family in text_string_to_metric_families(text):
        for item in family.samples:
            name = item.name.removesuffix("_total")
            if name in COUNTERS:
                result[name] = result.get(name, 0) + item.value
    return result


def select_shortest(queue):
    # Length uses known input tokens and the reserved output budget.
    winner = min(queue, key=lambda row: (len(row["prompt"]) + row["output"], row["at_s"]))
    queue.remove(winner)
    return winner


async def dispatch(client, rows, args):
    queue = deque()
    adapter = Adapter(args.engine, args.model)
    pending = set()
    start = time.perf_counter()
    scheduled = iter(rows)
    incoming = next(scheduled, None)
    results = []

    async def run(row):
        return await observe(client, adapter, row, start + row["at_s"], args)

    if args.dispatch == "fifo":
        gate = Admission(args.slots, len(rows))

        async def queued(row):
            await asyncio.sleep(max(0, start + row["at_s"] - time.perf_counter()))
            await gate.acquire(args.timeout)
            try:
                return await run(row)
            finally:
                gate.release()

        results = await asyncio.gather(*(queued(row) for row in rows))
        return {"summary": summarize(results, time.perf_counter() - start, [], args), "requests": results}

    while incoming or queue or pending:
        now = time.perf_counter() - start
        while incoming and incoming["at_s"] <= now:
            queue.append(incoming)
            incoming = next(scheduled, None)
        while queue and len(pending) < args.slots:
            pending.add(asyncio.create_task(run(select_shortest(queue))))
        delay = max(0, start + incoming["at_s"] - time.perf_counter()) if incoming else None
        if pending:
            done, pending = await asyncio.wait(pending, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
            results.extend(task.result() for task in done)
        elif delay is not None:
            await asyncio.sleep(delay)
    elapsed = time.perf_counter() - start
    return {"summary": summarize(results, elapsed, [], args), "requests": results}


def qualify(result, rows):
    by_id = {row["id"]: row for row in rows}
    for output in result["requests"]:
        request = by_id[output["id"]]
        answer = output["generated_text"].strip()
        expected = request["expected"]
        output.update(size=request["size"], tenant=request["tenant"], turn=request["turn"],
                      exact_id=output["status"] == "ok" and answer.startswith(expected) and
                      (len(answer) == len(expected) or not answer[len(expected)].isalnum()))
    result["requests"].sort(key=lambda row: row["id"])
    result["summary"]["expected_id_prefix"] = sum(row["exact_id"] for row in result["requests"])


async def main_run(args):
    workload = args.workload.read_bytes()
    rows = sorted(json.loads(workload)["agent"], key=lambda row: (row["at_s"], row["id"]))
    warm = [{**row, "output": 4} for row in rows[:6]]
    binary = smi_command()
    if not binary:
        raise RuntimeError("nvidia-smi is required")
    startup = args.startup.read_bytes()
    if not startup:
        raise ValueError("Engine startup evidence unavailable")
    output = {"workload_sha256": hashlib.sha256(workload).hexdigest(),
              "startup_log_sha256": hashlib.sha256(startup).hexdigest(),
              "condition": args.condition, "engine": args.engine, "dispatch": args.dispatch, "slots": args.slots,
              "slo": {"ttft_ms": args.slo_ttft, "e2e_ms": args.slo_e2e}, "trials": []}
    async with httpx.AsyncClient(base_url=args.url, trust_env=False, timeout=60.0,
                                 limits=httpx.Limits(max_connections=None)) as client:
        async def snapshot():
            response = await client.get("/metrics")
            response.raise_for_status()
            return metrics(response.text)

        for _ in range(args.repeats):
            if args.condition in {"prefix-on", "prefix-graphs"}:
                (await client.post("/reset_prefix_cache")).raise_for_status()
            for row in warm:
                result = await observe(client, Adapter(args.engine, args.model), row, time.perf_counter(), args)
                if result["status"] != "ok":
                    raise RuntimeError(f"Warm-up failed: {result['error']}")
            # vLLM emits metrics asynchronously. Settle before taking both samples.
            await asyncio.sleep(1.2)
            before = await snapshot()
            if args.dispatch == "direct":
                result = await trial(client, Adapter(args.engine, args.model), rows, args, binary)
            else:
                result = await dispatch(client, rows, args)
            await asyncio.sleep(1.2)
            after = await snapshot()
            result["engine_delta"] = {key: after[key] - before.get(key, 0) for key in after}
            result["idle_device"] = await asyncio.to_thread(sample_gpu, binary)
            qualify(result, rows)
            output["trials"].append(result)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
            print(args.condition, result["summary"], result["engine_delta"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18092")
    p.add_argument("--model", default="qwen-local")
    p.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--startup", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--dispatch", choices=("direct", "fifo", "shortest"), default="direct")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--slo-ttft", type=float, default=300)
    p.add_argument("--slo-e2e", type=float, default=1500)
    p.set_defaults(timeout=45, cache="off", rate=None)
    args = p.parse_args()
    if min(args.slots, args.repeats, args.slo_ttft, args.slo_e2e) <= 0:
        p.error("Slots, repeats and SLO deadlines must be positive")
    asyncio.run(main_run(args))


if __name__ == "__main__":
    main()
