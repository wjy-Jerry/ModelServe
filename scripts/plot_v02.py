"""Render median-of-repeats throughput and SLO goodput from measured runs."""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/v02/benchmark"))
    parser.add_argument("--out", type=Path, default=Path("evidence/v02/benchmark/comparison.png"))
    args = parser.parse_args()
    datasets = {}
    for file in args.evidence.glob("*.json"):
        item = json.loads(file.read_text(encoding="utf-8-sig"))
        if item.get("trials") and file.stem.endswith(("-c1", "-c4", "-arrival5")):
            engine, condition = file.stem.rsplit("-", 1)
            datasets.setdefault(engine, {})[condition] = item["trials"]
    if not datasets:
        raise ValueError("No completed comparisons")
    figure, panels = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    figure.suptitle("ModelServe v0.2 | Qwen 0.5B FP16 on RTX 4060 Laptop GPU")
    colors = {"llama": "#1f6f95", "transformers": "#ae5814", "vllm": "#186d55", "sglang": "#784c93"}
    labels = {"llama": "llama.cpp (Windows)", "transformers": "Transformers (Windows)",
              "vllm": "vLLM (WSL2)", "sglang": "SGLang (WSL2)"}
    for ax, conditions, measure, title, unit in (
        (panels[0], ["c1", "c4"], "throughput_tok_per_s", "Closed-loop throughput", "Output tokens/s"),
        (panels[1], ["arrival5"], "goodput_req_per_s", "Mixed workload at 5 arrivals/s", "SLO-qualified requests/s"),
    ):
        width = 0.8 / len(datasets)
        for i, (engine, series) in enumerate(sorted(datasets.items())):
            for n, condition in enumerate(conditions):
                if condition not in series:
                    continue
                values = [r["summary"][measure] for r in series[condition]]
                center = n - 0.4 + width * (i + 0.5)
                median = statistics.median(values)
                ax.bar(center, median, width, color=colors.get(engine),
                       label=labels.get(engine, engine) if n == 0 else None,
                       yerr=[[median-min(values)], [max(values)-median]], capsize=3)
        ax.set_xticks(range(len(conditions)), ["1 client", "4 clients"] if len(conditions)>1 else ["300 ms TTFT / 1.5 s E2E"])
        ax.set(title=title, ylabel=unit)
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
    handles, names = panels[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=len(handles), frameon=False)
    figure.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
