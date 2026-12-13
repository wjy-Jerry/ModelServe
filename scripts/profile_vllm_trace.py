"""Capture isolated vLLM CUDA traces and aggregate activity by phase."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import httpx

from modelserve.compare import Adapter


def aggregate(trace):
    def load():
        if trace.suffix == ".gz":
            return json.loads(gzip.decompress(trace.read_bytes()))
        return json.loads(trace.read_bytes())

    totals = Counter()
    kernels = Counter()
    runtime = Counter()
    features = Counter()
    counts = Counter()
    traces = load()["traceEvents"]
    for event in traces:
        category = event.get("cat", "")
        duration = event.get("dur", 0)
        name = event.get("name", "")
        if category in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime", "cuda_driver"):
            counts[category] += 1
            totals[category] += duration
        if category == "kernel":
            kernels[name] += duration
        if category == "cuda_runtime":
            runtime[name] += duration
        if category == "user_annotation" and name in ("Preprocess", "Forward", "Postprocess", "Sample", "Bookkeep"):
            features[name] += duration
    return {"events_by_category": dict(counts), "activity_total_us": dict(totals),
            "top_kernels_by_us": kernels.most_common(10), "top_cuda_runtime_by_us": runtime.most_common(10),
            "runner_annotation_total_us": dict(features)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:18092")
    args = p.parse_args()
    requests = json.loads(args.workload.read_bytes())["agent"]
    order = sorted(requests, key=lambda row: len(row["prompt"]))
    phases = [("prefill-short", order[0], 1), ("prefill-long", order[-1], 1),
              ("short-plus-decode", order[0], 17)]
    reports = {}
    adapter = Adapter("vllm", "qwen-local")
    with httpx.Client(base_url=args.url, trust_env=False, timeout=50) as client:
        for label, row, budget in phases:
            route, payload = adapter.request({**row, "output": budget}, cache=False)
            payload["stream"] = False
            payload.pop("stream_options")
            client.post(route, json=payload).raise_for_status()
            existing = set(args.traces.rglob("*.pt.trace.json*"))
            client.post("/start_profile").raise_for_status()
            try:
                result = client.post(route, json=payload)
                result.raise_for_status()
                assert result.json()["usage"]["completion_tokens"] == budget
            finally:
                client.post("/stop_profile").raise_for_status()
            for _ in range(20):
                candidates = set(args.traces.rglob("*.pt.trace.json*")) - existing
                if candidates:
                    break
                time.sleep(.25)
            profiles = [(path, aggregate(path)) for path in sorted(candidates)]
            workers = [(path, report) for path, report in profiles
                       if report["events_by_category"].get("kernel")]
            if len(workers) != 1:
                raise RuntimeError(f"Expected one GPU worker trace for {label}, found {len(workers)}")
            recorded, report = workers[0]
            name = label + (".pt.trace.json.gz" if recorded.suffix == ".gz" else ".pt.trace.json")
            recorded.rename(args.traces / name)
            frontend_names = []
            for index, (path, _) in enumerate(profiles):
                if path == recorded:
                    continue
                compression = ".gz" if path.suffix == ".gz" else ""
                frontend = f"{label}-frontend-{index}.pt.trace.json{compression}"
                path.rename(args.traces / frontend)
                frontend_names.append(frontend)
            reports[label] = {"input_tokens": len(row["prompt"]), "output_tokens": budget,
                              "trace": name, "frontend_traces": frontend_names, **report}
            args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
