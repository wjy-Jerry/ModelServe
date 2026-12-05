"""Render the GPU results as an exportable PNG."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/gpu"))
    parser.add_argument("--out", type=Path, default=Path("evidence/gpu/performance.png"))
    args = parser.parse_args()
    native = sorted([read(path) for path in (args.evidence / "q4").glob("concurrency-*.json")],
                    key=lambda item: item["parameters"]["concurrency"])
    baseline = read(args.evidence / "transformers-fp16.json")["batches"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    fig.suptitle("ModelServe | RTX 4060 Laptop GPU (8 GB)", fontsize=15)
    requests = [item["parameters"]["concurrency"] for item in native]
    if native:
        summaries = [item["summary"] for item in native]
        axes[0].plot(requests, [m["output_tokens_per_second"] for m in summaries], "o-", color="#1755ad")
        axes[1].plot(requests, [m["ttft_ms"]["p95"] for m in summaries], "o-", label="TTFT", color="#1755ad")
        axes[1].plot(requests, [m["e2e_ms"]["p95"] for m in summaries], "s-", label="End-to-end", color="#aa4505")
        axes[1].legend(loc="best", frameon=False)
        for ax in axes[:2]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(requests, [str(n) for n in requests])
    axes[0].set(title="llama.cpp Q4 | throughput", xlabel="Client concurrency", ylabel="Output tokens/s")
    axes[1].set(title="llama.cpp Q4 | P95 client latency", xlabel="Client concurrency", ylabel="Milliseconds")
    axes[2].bar([str(b["batch_size"]) for b in baseline],
                [b["output_tokens_per_second"] for b in baseline], color="#0d7765")
    axes[2].set(title="Transformers FP16 | fixed batches", xlabel="GPU batch size", ylabel="Output tokens/s")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)


if __name__ == "__main__":
    main()
