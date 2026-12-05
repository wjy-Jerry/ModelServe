"""Tiny deterministic instruction-following smoke test for two or more revisions."""
import argparse
import json
from pathlib import Path

from modelserve.sdk import ModelServe

CASES = [
    ("What is 2 + 3? Answer with only the number.", "5"),
    ("What is the capital of France? Answer with the city name only.", "Paris"),
    ("How many days are in one week? Answer with only the number.", "7"),
    ("Return exactly the word apple.", "apple"),
    ("What is the opposite of hot? Answer in one word.", "cold"),
    ("What is 9 - 3? Answer with only the number.", "6"),
    ("What is the largest planet? Answer with the planet name only.", "Jupiter"),
    ("How many sides does a triangle have? Answer with only the number.", "3"),
]


def normalize(answer):
    return answer.strip().rstrip(".").casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with ModelServe(args.url) as client:
        for question, expected in CASES:
            response = client.complete("qwen-local", [{"role": "user", "content": question}],
                                       max_tokens=16, temperature=0, seed=123, top_p=1)
            answer = response["choices"][0]["message"]["content"] or ""
            rows.append({"question": question, "expected": expected, "answer": answer,
                         "usage": response.get("usage"),
                         "exact_match": normalize(answer) == normalize(expected)})
    passed = sum(row["exact_match"] for row in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"revision": args.revision, "passed": passed, "rows": rows},
                                   indent=2), encoding="utf-8")
    print(f"{passed}/{len(rows)} exact matches")


if __name__ == "__main__":
    main()
