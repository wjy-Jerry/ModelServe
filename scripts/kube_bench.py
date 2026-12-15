"""Replay the archived Agent arrivals against explicitly simulated kind workers."""
import argparse
import asyncio
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import httpx

from modelserve.compare import Adapter, observe, summarize


class Fixture(Adapter):
    def request(self, row, cache):
        return "/v1/chat/completions", {
            "model": self.model, "messages": row["messages"], "max_tokens": row["output"],
            "stream": True, "stream_options": {"include_usage": True},
            "fixture": {"delay_ms": row["fixture_delay_ms"]},
        }


async def run(args):
    data = gzip.decompress(args.workload.read_bytes())
    rows = json.loads(data)["agent"]
    for index, row in enumerate(rows):
        # Fixed injection IDs across every policy and repeat.
        row["fixture_delay_ms"] = 4500 if index % 37 == 11 else (70 if index % 9 == 0 else 0)
    adapter = Fixture("fixture", args.model)
    async with httpx.AsyncClient(base_url=args.url, timeout=None, trust_env=False,
                                 limits=httpx.Limits(max_connections=None)) as client:
        started = time.perf_counter()

        async def replay(row):
            at = started + row["at_s"] * args.pace
            await asyncio.sleep(max(0, at - time.perf_counter()))
            observed = await observe(client, adapter, row, at, args)
            return {**observed, "size": row["size"], "fixture_delay_ms": row["fixture_delay_ms"]}

        records = await asyncio.gather(*(replay(row) for row in rows))
        elapsed = time.perf_counter() - started
    valid = [row for row in records if row["status"] == "ok"]
    prompt = sum(row["reported_prompt_tokens"] or 0 for row in valid)
    hit = sum(row["reported_cached_tokens"] or 0 for row in valid)
    summary = summarize(records, elapsed, [], args)
    summary["statuses"] = dict(Counter(row["status"] for row in records))
    summary["rejection_rate"] = summary["statuses"].get("http_429", 0) / len(records)
    summary["router_timeout_rate"] = summary["statuses"].get("http_504", 0) / len(records)
    summary["fixture_cached_prompt_fraction"] = hit / prompt if prompt else None
    summary["cohorts"] = {name: summarize([row for row in records if row["size"] == name], elapsed, [], args)
                          for name in sorted({row["size"] for row in records})}
    artifact = {"backend": "controlled SSE fixture, no model execution", "policy": args.policy, "repeat": args.repeat,
                "workload_sha256": sha256(data).hexdigest(), "arrival_time_scale": args.pace,
                "summary": summary, "requests": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
    print(args.policy, args.repeat, summary["statuses"], f'{summary["goodput_req_per_s"]:.2f} goodput req/s', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:18180")
    cli.add_argument("--model", default="fixture")
    cli.add_argument("--policy", required=True)
    cli.add_argument("--repeat", required=True, type=int)
    cli.add_argument("--workload", default=Path("evidence/v03/workload.json.gz"), type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--pace", type=float, default=float(os.getenv("KUBE_PACE", "1")))
    cli.set_defaults(cache="off", timeout=9, slo_ttft=300, slo_e2e=1500)
    args = cli.parse_args()
    if not 0 < args.pace <= 10:
        cli.error("pace must be greater than zero and at most 10")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
