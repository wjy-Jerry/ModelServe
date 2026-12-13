"""Generate fixed transcripts so earlier generations cannot change later offered load."""
import argparse
import json
from pathlib import Path
from string import ascii_uppercase


def catalog(length):
    return " ".join(
        f"Inventory entry {i:04d} maps dock {i % 7} to district {i % 13}. "
        "A missing label requires an inventory review." for i in range(length)
    )


def build(tokenize):
    groups = {size: catalog(size) for size in (8, 32, 72)}
    rows = []
    for burst in range(8):
        session_order = list(range(6))
        for turn in range(3):
            # Replay completed history while keeping two waves of sessions in flight.
            for index in session_order:
                label = ascii_uppercase[burst * 3 + index % 3]
                key = f"DOCK-{label}{index}"
                long = index < 2 or (index == 2 and turn == 2)
                size = (72 if index % 2 == 0 else 32) if long else 8
                system = "You are an inventory agent. Follow the final user instruction exactly.\n" + groups[size]
                messages = [{"role": "system", "content": system}]
                for previous in range(turn):
                    messages.extend([
                        {"role": "user", "content": f"Find the stock record for {key} in phase {previous}."},
                        {"role": "assistant", "content": f'{{"tool":"inventory","key":"{key}"}}'},
                        {"role": "user", "content": f"Tool observation: {key} is ready for the next inventory phase."},
                    ])
                messages.append({"role": "user", "content":
                    f"The current record identifier is {key}. Reply with only that identifier. Session {burst}-{index}."})
                rows.append({"id": f"{burst:02d}-{turn}-{index}", "tenant": "bulk" if index < 2 else "interactive",
                             "session": f"{burst}-{index}", "turn": turn + 1, "size": "long" if long else "short",
                             "at_s": round(burst * 0.88 + turn * 0.21 + index * 0.008, 3),
                             "expected": key, "messages": messages, "prompt": tokenize(messages),
                             "output": 48 if long else 12})
    return rows


def main():
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = build(lambda messages: tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    if any(len(row["prompt"]) + row["output"] > 3072 for row in rows):
        raise ValueError("A request exceeds the engine context")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"agent": rows}, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
