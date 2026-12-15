"""Replay a shared token workload against several streaming inference APIs."""
import argparse
import asyncio
import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .gpu import sample_gpu, smi_command
from .stats import percentiles


@dataclass
class StreamEvent:
    text: str = ""
    token_ids: list[int] | None = None
    count: int | None = None
    done: bool = False
    prompt_tokens: int | None = None
    cached_tokens: int | None = None


class Adapter:
    def __init__(self, engine, model):
        self.engine = engine
        self.model = model

    def request(self, row, cache):
        if self.engine == "llama":
            return "/completion", {
                "prompt": row["prompt"], "n_predict": row["output"], "stream": True,
                "temperature": 0, "top_p": 1, "seed": 123, "ignore_eos": True,
                "return_tokens": True, "cache_prompt": cache,
            }
        payload = {
            "model": self.model, "prompt": row["prompt"], "max_tokens": row["output"],
            "stream": True, "temperature": 0, "top_p": 1, "seed": 123,
            "ignore_eos": True, "stream_options": {"include_usage": True},
        }
        if self.engine in ("vllm", "transformers"):
            payload["return_token_ids"] = True
        return "/v1/completions", payload

    def event(self, data):
        if data == "[DONE]":
            return StreamEvent(done=True)
        value = json.loads(data)
        if "error" in value:
            raise ValueError(str(value["error"])[:350])
        if self.engine == "llama":
            done = bool(value.get("stop"))
            count = (value.get("timings") or {}).get("predicted_n", value.get("tokens_predicted"))
            return StreamEvent(value.get("content") or "", value.get("tokens"), count if done else None, done)
        choice = (value.get("choices") or [{}])[0]
        usage = value.get("usage") or {}
        return StreamEvent(choice.get("text") or (choice.get("delta") or {}).get("content") or "",
                           choice.get("token_ids"), usage.get("completion_tokens"),
                           prompt_tokens=usage.get("prompt_tokens"),
                           cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


async def observe(client, adapter, row, scheduled, options):
    start = time.perf_counter()
    marks, text_marks, text_parts, generated_ids = [], [], [], []
    exact_events = 0
    status, count, done, message = "ok", None, False, None
    prompt_tokens, cached_tokens = None, None
    try:
        route, payload = adapter.request(row, options.cache == "on")
        async with asyncio.timeout(options.timeout):
            async with client.stream("POST", route, json=payload) as response:
                if not response.is_success:
                    error = (await response.aread()).decode(errors="replace")[:350]
                    status = f"http_{response.status_code}"
                    raise ValueError(error)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = adapter.event(line[5:].strip())
                    now = time.perf_counter()
                    if event.text:
                        text_marks.append(now)
                        text_parts.append(event.text)
                    if event.token_ids and not event.done:
                        exact_events += len(event.token_ids)
                        marks.append((now, len(event.token_ids)))
                        generated_ids.extend(event.token_ids)
                    if event.count is not None:
                        count = event.count
                    if event.prompt_tokens is not None:
                        prompt_tokens = event.prompt_tokens
                    if event.cached_tokens is not None:
                        cached_tokens = event.cached_tokens
                    if event.done:
                        done = True
                        break
        if not done or count != row["output"] or not (text_marks or marks):
            raise ValueError(f"expected {row['output']} tokens, observed {count}, terminal={done}")
    except (TimeoutError, httpx.TimeoutException):
        status, message = "timeout", "deadline expired"
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        message = str(exc)
        if any(s in message.lower() for s in ("out of memory", "cuda oom")):
            status = "oom"
        elif status == "ok":
            status = "invalid_stream"
    e2e = time.perf_counter() - start
    dispatch = start - scheduled
    token_arrivals = [t for t, _ in marks]
    itl = [(after[0] - before[0]) * 1000 for before, after in zip(marks, marks[1:])
           if before[1] == after[1] == 1]
    to_ms = lambda value: value * 1000
    first = to_ms(text_marks[0] - start) if text_marks else None
    return {
        "id": row["id"], "input_tokens": len(row["prompt"]), "planned_output": row["output"],
        "output": count or 0, "status": status, "error": message,
        "reported_prompt_tokens": prompt_tokens, "reported_cached_tokens": cached_tokens,
        "generated_text": "".join(text_parts), "generated_ids": generated_ids,
        "dispatch_lag_ms": to_ms(dispatch), "ttft_ms": first, "e2e_ms": to_ms(e2e),
        "arrival_to_completion_ms": to_ms(e2e + dispatch),
        "token_events_observed": exact_events, "itl_ms": itl,
        "token_first_ms": to_ms(token_arrivals[0]-start) if token_arrivals else None,
        "tpot_ms": to_ms(token_arrivals[-1]-token_arrivals[0])/(count-1)
        if count and count > 1 and exact_events == count else None,
        "text_gap_ms": [to_ms(b-a) for a, b in zip(text_marks, text_marks[1:])],
    }


def summarize(rows, elapsed, samples, options):
    ok = [row for row in rows if row["status"] == "ok"]
    good = sum(row["ttft_ms"] is not None and
               row["ttft_ms"] + row["dispatch_lag_ms"] <= options.slo_ttft and
               row["arrival_to_completion_ms"] <= options.slo_e2e for row in ok)
    devices = [device for sample in samples for device in sample["devices"]]
    return {
        "requests": len(rows), "successful": len(ok), "within_slo": good,
        "goodput_req_per_s": good / elapsed,
        "throughput_tok_per_s": sum(row["output"] for row in ok) / elapsed,
        "throughput_req_per_s": len(ok) / elapsed, "duration_s": elapsed,
        "error_rate": 1 - len(ok) / len(rows),
        "oom_rate": sum(row["status"] == "oom" for row in rows) / len(rows),
        "timeout_rate": sum(row["status"] == "timeout" for row in rows) / len(rows),
        "gpu_peak_mib": max((x["used_mib"] for x in devices), default=None),
        "gpu_utilization_pct": percentiles([x["utilization_pct"] for x in devices]),
        "itl_ms": percentiles([v for row in ok for v in row["itl_ms"]]),
        "text_gap_ms": percentiles([v for row in ok for v in row["text_gap_ms"]]),
        **{field: percentiles([row[field] for row in ok if row[field] is not None])
           for field in ("ttft_ms", "e2e_ms", "tpot_ms", "dispatch_lag_ms",
                         "arrival_to_completion_ms")},
    }


async def trial(client, adapter, rows, options, binary):
    samples = []
    started = time.perf_counter()

    async def gpu():
        while True:
            sample_time = time.perf_counter() - started
            samples.append({"t_s": sample_time, "devices": await asyncio.to_thread(sample_gpu, binary)})
            await asyncio.sleep(0.25)

    async def scheduled(i, row):
        at = started + (row["at_s"] if "at_s" in row else i / options.rate)
        await asyncio.sleep(max(0, at - time.perf_counter()))
        return await observe(client, adapter, row, at, options)

    async def worker(work, results):
        for row in work:
            results.append(await observe(client, adapter, row, time.perf_counter(), options))

    probe = asyncio.create_task(gpu())
    try:
        if options.rate or all("at_s" in row for row in rows):
            results = await asyncio.gather(*(scheduled(i, row) for i, row in enumerate(rows)))
        else:
            results, work = [], iter(rows)
            await asyncio.gather(*(worker(work, results) for _ in range(options.concurrency)))
        elapsed = time.perf_counter() - started
        if probe.done():
            await probe
    finally:
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)
    return {"summary": summarize(results, elapsed, samples, options), "gpu_samples": samples,
            "requests": sorted(results, key=lambda row: row["id"])}


async def main_run(options):
    binary = smi_command()
    if binary is None:
        raise RuntimeError("An NVIDIA device and nvidia-smi are required for this harness")
    startup = options.engine_log.read_bytes()
    if not startup:
        raise ValueError("Provide a real engine startup log that identifies GPU execution")
    workload = options.workload.read_bytes()
    jobs = json.loads(workload)
    rows = jobs[options.workload_name]
    if not 1 <= len(rows) <= 1000 or any(not row["prompt"] or row["output"] < 1 for row in rows):
        raise ValueError("Invalid workload size or token budget")
    options.revision = options.revision.strip()
    adapter = Adapter(options.engine, options.model)
    results = []
    async with httpx.AsyncClient(base_url=options.url, trust_env=False, timeout=None,
                                 limits=httpx.Limits(max_connections=None)) as client:
        for repeat in range(options.repeats):
            for row in rows[:options.warmup]:
                warmup = await observe(client, adapter, row, time.perf_counter(), options)
                if warmup["status"] != "ok":
                    raise RuntimeError(f"Warm-up failed: {warmup}")
            result = await trial(client, adapter, rows, options, binary)
            results.append(result)
            print(f"{options.engine} repeat {repeat+1}: {result['summary']}", flush=True)
    payload = {
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(options).items()},
        "platform": platform.platform(), "engine_host": options.engine_host,
        "workload_sha256": hashlib.sha256(workload).hexdigest(),
        "startup_log_sha256": hashlib.sha256(startup).hexdigest(), "trials": results,
    }
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if any(row["summary"]["successful"] for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["llama", "vllm", "sglang", "transformers"], required=True)
    parser.add_argument("--engine-host", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--engine-log", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--workload-name", default="uniform")
    parser.add_argument("--out", type=Path, required=True)
    strategy = parser.add_mutually_exclusive_group(required=True)
    strategy.add_argument("--concurrency", type=int)
    strategy.add_argument("--rate", type=float)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--slo-ttft", type=float, default=300, help="arrival to visible token in ms")
    parser.add_argument("--slo-e2e", type=float, default=1500, help="arrival to complete response in ms")
    parser.add_argument("--cache", choices=["off", "on"], default="off",
                        help="For llama.cpp only; other engines set cache flags at launch")
    options = parser.parse_args()
    supplied = options.rate if options.rate is not None else options.concurrency
    if supplied <= 0 or options.repeats <= 0 or min(options.timeout, options.slo_ttft, options.slo_e2e) <= 0:
        parser.error("load, repeat count, timeout, and SLO thresholds must be positive")
    if options.warmup < 0:
        parser.error("warmup cannot be negative")
    return asyncio.run(main_run(options))


if __name__ == "__main__":
    raise SystemExit(main())
