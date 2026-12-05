"""Score a frozen local suite with deterministic string and strict JSON rubrics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from modelserve.sdk import ModelServe

TOOL_FORMAT = " Return only one JSON object with keys name and arguments. Arguments must be a JSON object."


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate field: {key}")
        obj[key] = value
    return obj


def score(category, actual, expected):
    if not isinstance(actual, str):
        return "missing_content"
    actual = actual.strip()
    if category in {"json", "tools"}:
        try:
            observed = json.loads(actual, object_pairs_hook=unique_object)
        except ValueError:
            return "malformed_json"
        # Canonical JSON is type-sensitive: false, 0, and 0.0 are different.
        equal = json.dumps(observed, sort_keys=True) == json.dumps(expected, sort_keys=True)
        return "match" if equal else "different_json"
    if category == "knowledge":
        return "match" if actual.rstrip(".").casefold() == expected.casefold() else "different_answer"
    return "match" if actual == expected else "different_answer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dataset", type=Path, default=Path("eval/quality-v02.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoded = args.dataset.read_bytes()
    cases = [json.loads(line) for line in encoded.splitlines()]
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("duplicate evaluation case ID")
    by_category = {}
    observations = []
    with ModelServe(args.url) as client:
        for case in cases:
            prompt = case["prompt"] + (TOOL_FORMAT if case["category"] == "tools" else "")
            reply = client.complete(args.model, [{"role": "user", "content": prompt}],
                                    max_tokens=96, temperature=0, top_p=1, seed=123,
                                    cache_prompt=False)
            choice = reply["choices"][0]
            actual = choice["message"].get("content")
            result = score(case["category"], actual, case["expected"])
            by_category.setdefault(case["category"], Counter())[result] += 1
            observations.append({**case, "submitted_prompt": prompt, "response": reply,
                                 "score": result})
    payload = {"revision": args.revision, "dataset_sha256": hashlib.sha256(encoded).hexdigest(),
               "generation": {"max_tokens": 96, "temperature": 0, "top_p": 1, "seed": 123,
                              "cache_prompt": False},
               "scores": by_category, "observations": observations}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(by_category))


if __name__ == "__main__":
    main()
