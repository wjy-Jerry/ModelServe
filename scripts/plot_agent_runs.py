"""Plot measured repeat ranges from the Agent summary."""
import argparse
import json
from pathlib import Path


def main():
    from matplotlib import pyplot as plt

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    results = json.loads(args.summary.read_bytes())
    order = ("baseline", "prefix-on", "budget-128", "budget-128-quiet-repeat", "budget-1536",
             "budget-3072", "chunk-off", "kv-64", "kv-40", "seqs-8", "graphs", "prefix-graphs", "sglang")
    by_name = {row["condition"]: row for row in results}
    chosen = [by_name[name] for name in order if name in by_name]
    fig, axes = plt.subplots(1, 2, figsize=(12, .32 * len(chosen) + 1.8), sharey=True, layout="constrained")
    colors = ["#008276" if row["condition"] in ("prefix-on", "prefix-graphs") else "#415a77" for row in chosen]
    panels = [
        (axes[0], [row["throughput_tok_per_s"] for row in chosen], "Output tokens / s", 1),
        (axes[1], [row["arrival_to_text_ms"]["p95"] for row in chosen], "P95 arrival to visible text (s)", 1000),
    ]
    for axis, values, label, divisor in panels:
        filtered = [(i, value) for i, value in enumerate(values) if value is not None]
        y = [i for i, _ in filtered]
        medians = [value["median"] / divisor for _, value in filtered]
        bounds = [[(value["median"] - value["min"]) / divisor for _, value in filtered],
                  [(value["max"] - value["median"]) / divisor for _, value in filtered]]
        axis.barh(y, medians, color=[colors[i] for i in y], xerr=bounds, height=.65,
                  error_kw={"elinewidth": 1.3, "capsize": 2.5})
        axis.grid(axis="x", alpha=.25)
        axis.set_xlabel(label)
    axes[0].set_yticks(range(len(chosen)), [row["condition"] for row in chosen])
    axes[0].invert_yaxis()
    fig.suptitle("Agent load replay on RTX 4060 Laptop GPU, median and observed repeat range")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=145, facecolor="white")


if __name__ == "__main__":
    main()
