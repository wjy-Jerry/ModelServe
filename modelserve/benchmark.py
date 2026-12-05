"""Closed-loop GPU load generator with auditable per-request observations."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import statistics
import time
from pathlib import Path

import httpx

from .gpu import sample_gpu, smi_command
from .stats import percentiles


def report(rows, gpu, elapsed):
    success = [row for row in rows if row["status"] == "ok"]
    denominator = len(rows)
    tokens = sum(row["tokens"] for row in success)
    fields = ["ttft_ms", "e2e_ms", "tpot_ms", "queue_ms", "prefill_ms", "cached_tokens"]
    summary = {field: percentiles([row[field] for row in success if row.get(field) is not None])
               for field in fields}
    utilization = [entry["utilization_pct"] for sample in gpu for entry in sample["devices"]]
    memory = [entry["used_mib"] for sample in gpu for entry in sample["devices"]]
    return {"requests": denominator, "successful": len(success), "error_rate": 1-len(success)/denominator,
            "timeout_rate": sum(row["status"] == "timeout" for row in rows)/denominator,
            "oom_rate": sum(row["status"] == "oom" for row in rows)/denominator,
            "output_tokens_per_second": tokens/elapsed, "requests_per_second": len(success)/elapsed,
            "duration_s": elapsed, "median_sampled_gpu_utilization_pct": statistics.median(utilization)
            if utilization else None, "peak_sampled_gpu_memory_mib": max(memory, default=None),
            "itl_ms": percentiles([v for row in success for v in row["itl_ms"]]), **summary}


async def tokenize(client, text):
    result = await client.post("/tokenize", json={"content": text, "parse_special": True})
    result.raise_for_status()
    return result.json()["tokens"]


async def request(client, index, options, prompt):
    native = options.mode == "native"
    payload = ({"prompt": prompt, "n_predict": options.output_tokens, "return_tokens": True,
                "cache_prompt": options.cache == "on", "ignore_eos": True}
               if native else {"model": options.model, "max_tokens": options.output_tokens,
                               "messages": [{"role": "user", "content": prompt}],
                               "stream_options": {"include_usage": True}})
    payload.update(stream=True, temperature=0, seed=123, top_p=1)
    endpoint = "/completion" if native else "/v1/chat/completions"
    started = time.perf_counter()
    times, count, status, finished = [], None, "ok", False
    queue, first, last_token, prefill, cached, error = None, None, None, None, None, None
    try:
        async with asyncio.timeout(options.timeout):
            async with client.stream("POST", endpoint, json=payload) as response:
                if not response.is_success:
                    message = (await response.aread()).decode(errors="replace")
                    status = "timeout" if response.status_code == 504 else f"http_{response.status_code}"
                    raise ValueError(message[:300])
                queue_header = response.headers.get("x-modelserve-queue-ms")
                queue = float(queue_header) if queue_header is not None else None
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = line[5:].strip()
                    if event == "[DONE]":
                        finished = True
                        break
                    data = json.loads(event)
                    if "error" in data:
                        if isinstance(data["error"], dict) and str(data["error"].get("code")) == "504":
                            status = "timeout"
                        raise ValueError(str(data["error"])[:300])
                    timing = data.get("timings") or {}
                    if native:
                        tokens = data.get("tokens") or []
                        if tokens and not data.get("stop"):
                            now = time.perf_counter()
                            first = first if first is not None else now
                            # Keep ITL only for adjacent singleton events. Batched emission
                            # does not expose the individual token arrival times.
                            if len(tokens) == 1 and last_token is not None:
                                times.append((now - last_token)*1000)
                            last_token = now if len(tokens) == 1 else None
                            last_arrival = now
                        if data.get("stop"):
                            finished = True
                            count = timing.get("predicted_n", data.get("tokens_predicted"))
                            prefill = timing.get("prompt_ms")
                            cached = timing.get("cache_n")
                            break
                    else:
                        if data.get("usage"):
                            count = data["usage"].get("completion_tokens")
                        if any(c.get("delta", {}).get("content") for c in data.get("choices", [])):
                            now = time.perf_counter()
                            first = first if first is not None else now
                            last_arrival = now
                if not finished or not isinstance(count, int) or count <= 0 or first is None:
                    raise ValueError("stream lacks terminal event, usage, or token/content events")
                if native and count != options.output_tokens:
                    raise ValueError(f"expected {options.output_tokens} output tokens, received {count}")
    except (TimeoutError, httpx.TimeoutException):
        status, error = "timeout", "client deadline"
    except (ValueError, httpx.HTTPError) as exc:
        error = str(exc)
        if any(label in error.lower() for label in ("out of memory", "out of device memory", "cuda oom")):
            status = "oom"
        elif status == "ok":
            status = "invalid_stream"
    return {"index": index, "status": status, "error": error, "tokens": count or 0,
            "ttft_ms": (first-started)*1000 if first is not None else None, "itl_ms": times,
            "tpot_ms": (last_arrival-first)*1000/(count-1) if first is not None and count and count > 1 else None,
            "e2e_ms": (time.perf_counter()-started)*1000, "queue_ms": queue,
            "prefill_ms": prefill, "cached_tokens": cached}


async def run(options):
    binary = smi_command()
    if not binary:
        raise RuntimeError("nvidia-smi is required for GPU experiments")
    verify = Path(options.backend_log)
    backend_evidence = verify.read_text(encoding="utf-8", errors="replace")
    if "CUDA0" not in backend_evidence or not re.search(
        r"offloaded [1-9]\d*/\d+ layers to GPU", backend_evidence
    ):
        raise RuntimeError("Expected llama.cpp CUDA layer offload evidence in the backend log")
    print(f"GPU preflight: {sample_gpu(binary)}", flush=True)
    async with httpx.AsyncClient(base_url=options.url, timeout=None, trust_env=False,
                                 headers={"Authorization": f"Bearer {options.api_key}"}
                                 if options.api_key else {}) as client:
        template = "An engineer measured the latency and throughput of a small language model. "
        if options.mode == "native":
            sequence = await tokenize(client, template*(options.input_tokens//12 + 10))
            prefix = sequence[:options.input_tokens - 8]
            suffixes = [await tokenize(client, f" Item {i:04d}: continue the report. ")
                        for i in range(max(options.requests, options.warmup))]
            prompts = [prefix + suffix[-8:] for suffix in suffixes]
            if any(len(prompt) != options.input_tokens for prompt in prompts):
                raise RuntimeError("input token budget was not achieved")
        else:
            prompts = [template*(options.input_tokens//12) + f" Item {i}: continue the report."
                       for i in range(max(options.requests, options.warmup))]
        for i in range(options.warmup):
            warmup = await request(client, i, options, prompts[i])
            if warmup["status"] != "ok":
                raise RuntimeError(f"Warmup failed: {warmup}")
        rows, gpu = [], []
        indices = iter(range(options.requests))
        async def worker():
            for i in indices:
                rows.append(await request(client, i, options, prompts[i]))

        async def sample():
            while True:
                gpu.append({"t_s": time.perf_counter() - started,
                            "devices": await asyncio.to_thread(sample_gpu, binary)})
                await asyncio.sleep(0.2)

        started = time.perf_counter()
        probe = asyncio.create_task(sample())
        try:
            await asyncio.gather(*(worker() for _ in range(options.concurrency)))
        finally:
            elapsed = time.perf_counter() - started
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        if not gpu:
            gpu.append({"t_s": elapsed, "devices": await asyncio.to_thread(sample_gpu, binary)})
    parameters = {key: value for key, value in vars(options).items() if key != "api_key"}
    if options.mode == "gateway":
        parameters["cache"] = "backend_default"
        parameters["input_tokens_exact"] = False
    data = {"parameters": parameters,
            "environment": {"platform": platform.platform(), "python": platform.python_version()},
            "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "summary": report(rows, gpu, elapsed), "gpu_samples": gpu,
            "requests": sorted(rows, key=lambda row: row["index"])}
    output = Path(options.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data["summary"]))
    return 0 if data["summary"]["successful"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["native", "gateway"], default="native")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", default=os.getenv("MODELSERVE_API_KEY"))
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--backend-log", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--cache", choices=["on", "off"], default="off",
                        help="Prefix reuse for native mode; chat uses the upstream default")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    if min(options.requests, options.concurrency, options.output_tokens, options.timeout) <= 0:
        parser.error("request count, concurrency, output budget and timeout must be positive")
    if options.input_tokens < 16 or options.warmup < 0:
        parser.error("input budget must be at least 16 and warmup cannot be negative")
    return asyncio.run(run(options))


if __name__ == "__main__":
    raise SystemExit(main())
