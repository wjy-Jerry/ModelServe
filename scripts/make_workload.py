"""Build deterministic Qwen token sequences from a pinned local tokenizer."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def make(tokenizer, specifications):
    paragraph = "The research team recorded latency, memory, and throughput under controlled conditions. "
    rows = []
    for index, (length, output) in enumerate(specifications):
        prefix = tokenizer.encode(paragraph * 300, add_special_tokens=False)[:length - 12]
        suffix = tokenizer.encode(f" Record {index:04d}. Continue the report in full sentences.",
                                  add_special_tokens=False)[-12:]
        assert len(prefix + suffix) == length
        rows.append({"id": index, "prompt": prefix + suffix, "output": output})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    jobs = {"uniform": make(tokenizer, [(128, 32)] * 16),
            "mixed": make(tokenizer, [(128, 24), (1536, 64), (256, 40), (1024, 32)] * 4)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jobs, separators=(",", ":")), encoding="utf-8")
