"""Summarize three-repeat Agent results, preserving cohort tails and token parity."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from modelserve.stats import percentiles


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def spread(values):
    values = [value for value in values if value is not None]
    return {"min": min(values), "median": median(values), "max": max(values)} if values else None


def cohort(trial, group, args):
    rows = [row for row in trial["requests"] if row["size"] == group]
    ok = [row for row in rows if row["status"] == "ok"]
    first = [row["dispatch_lag_ms"] + row["ttft_ms"] for row in ok if row["ttft_ms"] is not None]
    return {"arrival_to_text_ms": percentiles(first), "arrive_to_done_ms": percentiles(
                [row["arrival_to_completion_ms"] for row in ok]),
            "completed": len(ok), "offered": len(rows),
            "slo_pass": sum(row["ttft_ms"] is not None and
                            row["dispatch_lag_ms"] + row["ttft_ms"] <= args["ttft_ms"] and
                            row["arrival_to_completion_ms"] <= args["e2e_ms"] for row in ok)}


def summarize(data, baseline):
    trials = data["trials"]
    by_id = {row["id"]: row for row in baseline["trials"][0]["requests"]}
    matching = [
        sum(row["generated_ids"] == by_id[row["id"]]["generated_ids"]
            for row in trial["requests"] if row["status"] == "ok" and row["generated_ids"])
        for trial in trials
    ]
    comparable = [sum(bool(row["generated_ids"]) and row["status"] == "ok" for row in trial["requests"])
                  for trial in trials]
    base = {"condition": data["condition"], "engine": data.get("engine", "vllm"),
            "workload_sha256": data["workload_sha256"], "repeats": len(trials),
            "token_sequence_matches_vs_reference": matching, "token_comparable_requests": comparable}
    scalar = ("requests", "successful", "within_slo", "throughput_tok_per_s", "throughput_req_per_s",
              "goodput_req_per_s", "error_rate", "oom_rate", "timeout_rate", "gpu_peak_mib")
    for key in scalar:
        base[key] = spread([trial["summary"][key] for trial in trials])
    # Older recorded trials can flag a leading ID before an aborted stream.
    base["expected_id_prefix"] = spread([
        sum(row["status"] == "ok" and row["exact_id"] for row in trial["requests"]) for trial in trials
    ])
    for key in ("ttft_ms", "tpot_ms", "itl_ms", "arrival_to_completion_ms", "dispatch_lag_ms",
                "gpu_utilization_pct"):
        base[key] = {p: spread([trial["summary"][key].get(p) for trial in trials])
                     for p in ("p50", "p95", "p99")}
    base["prefix_token_hit_rate"] = spread([
        trial["engine_delta"]["vllm:prefix_cache_hits"] / trial["engine_delta"]["vllm:prefix_cache_queries"]
        for trial in trials if trial["engine_delta"].get("vllm:prefix_cache_queries", 0)
    ])
    base["preemptions"] = spread([trial["engine_delta"].get("vllm:num_preemptions") for trial in trials])
    all_first, tokens_first = [], []
    for trial in trials:
        first = [row["dispatch_lag_ms"] + row["ttft_ms"] for row in trial["requests"]
                 if row["status"] == "ok" and row["ttft_ms"] is not None]
        all_first.append(percentiles(first))
        tokens_first.append(percentiles([row["dispatch_lag_ms"] + row["token_first_ms"]
                                        for row in trial["requests"] if row["status"] == "ok" and
                                        row["token_first_ms"] is not None]))
    base["arrival_to_text_ms"] = {p: spread([trial.get(p) for trial in all_first])
                                  for p in ("p50", "p95", "p99")}
    base["arrival_to_token_ms"] = {p: spread([trial.get(p) for trial in tokens_first])
                                   for p in ("p50", "p95", "p99")}
    base["cohorts"] = {
        group: [cohort(trial, group, data["slo"]) for trial in trials]
        for group in ("short", "long")
    }
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("measurements", nargs="+", type=Path)
    args = p.parse_args()
    baseline = read(args.baseline)
    runs = []
    for item in args.measurements:
        result = read(item)
        if result["workload_sha256"] != baseline["workload_sha256"]:
            raise ValueError(f"Different workload in {item}")
        runs.append(summarize(result, baseline))
    args.out.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
