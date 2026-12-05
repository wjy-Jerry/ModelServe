"""Run real single-GPU serial and fixed-batch greedy generation."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from modelserve.gpu import sample_gpu, smi_command
from modelserve.stats import percentiles


class TimingStreamer:
    def __init__(self):
        self.prefill_callback = True
        self.times = []

    def put(self, _tokens):
        if self.prefill_callback:
            self.prefill_callback = False
        else:
            self.times.append(time.perf_counter())

    def end(self):
        pass


def generate(model, prompts, eos_id, output):
    inputs = torch.tensor(prompts, device="cuda")
    config = GenerationConfig(max_new_tokens=output, do_sample=False, use_cache=True,
                              eos_token_id=None, pad_token_id=eos_id)
    streamer = TimingStreamer()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        tokens = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=config, streamer=streamer)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    times = streamer.times
    n = tokens.shape[-1] - inputs.shape[-1]
    if not times or n != output:
        raise RuntimeError(f"unexpected greedy budget: {n} tokens, {len(times)} times")
    return {"tokens_per_request": n, "elapsed_s": elapsed,
            "ttft_ms": (times[0]-started)*1000,
            "tpot_ms": (times[-1]-times[0])*1000/(n-1) if n > 1 else None,
            "itl_ms": [(b-a)*1000 for a, b in zip(times, times[1:])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--requests", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA PyTorch installation and visible NVIDIA card are required")
    if args.input_tokens < 16 or args.output_tokens < 2 or not args.batch_sizes or min(args.batch_sizes) < 1:
        parser.error("require at least 16 input tokens, 2 output tokens, and positive batch sizes")
    if args.requests < 1 or any(args.requests % n for n in args.batch_sizes):
        parser.error("requests must be positive and divisible by every batch size")
    digest = hashlib.sha256()
    with (args.model_dir / "model.safetensors").open("rb") as weights:
        for block in iter(lambda: weights.read(2**20), b""):
            digest.update(block)
    sha = digest.hexdigest()
    gauge = smi_command()
    idle = sample_gpu(gauge) if gauge else []
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                               dtype=torch.float16).to("cuda").eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    template = "An engineer measured the latency and throughput of a small language model. "
    prefix = tokenizer.encode(template*(args.input_tokens//12+10),
                              add_special_tokens=False)[:args.input_tokens-8]
    suffixes = [tokenizer.encode(f" Item {i:04d}: continue the report. ", add_special_tokens=False)
                for i in range(args.requests)]
    prompts = [prefix+suffix[-8:] for suffix in suffixes]
    if any(len(prompt) != args.input_tokens for prompt in prompts):
        raise RuntimeError("input budget mismatch")
    cold = generate(model, prompts[:1], tokenizer.eos_token_id, args.output_tokens)
    warm = generate(model, prompts[:1], tokenizer.eos_token_id, args.output_tokens)
    quality = []
    for question, expected in [
        ("What is 2 + 3? Answer with only the number.", "5"),
        ("What is the capital of France? Answer with the city name only.", "Paris"),
        ("How many days are in one week? Answer with only the number.", "7"),
        ("Return exactly the word apple.", "apple"),
        ("What is the opposite of hot? Answer in one word.", "cold"),
        ("What is 9 - 3? Answer with only the number.", "6"),
        ("What is the largest planet? Answer with the planet name only.", "Jupiter"),
        ("How many sides does a triangle have? Answer with only the number.", "3"),
    ]:
        inputs = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                               add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to("cuda")
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, max_new_tokens=16)
        answer = tokenizer.decode(result[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        quality.append({"question": question, "expected": expected, "answer": answer,
                        "exact_match": answer.strip().rstrip(".").casefold() == expected.casefold()})
    data = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "transformers": transformers.__version__, "runtime_cuda": torch.version.cuda,
            "os": platform.platform(), "weights_sha256": sha, "revision": args.revision,
            "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "input_tokens": args.input_tokens, "output_tokens": args.output_tokens, "load_s": load_s,
            "first_request": cold, "warm_request": warm, "idle_gpu": idle,
            "quality_smoke": quality, "batches": []}
    for batch in args.batch_sizes:
        generate(model, prompts[:batch], tokenizer.eos_token_id, args.output_tokens)
        torch.cuda.reset_peak_memory_stats()
        rows = [generate(model, prompts[i:i+batch], tokenizer.eos_token_id, args.output_tokens)
                for i in range(0, len(prompts), batch)]
        elapsed = sum(row["elapsed_s"] for row in rows)
        data["batches"].append({"batch_size": batch, "requests": args.requests,
                                "output_tokens_per_second": args.requests*args.output_tokens/elapsed,
                                "gpu_allocator_peak_mib": torch.cuda.max_memory_allocated()/2**20,
                                "ttft_ms": percentiles([row["ttft_ms"] for row in rows]),
                                "itl_ms": percentiles([x for row in rows for x in row["itl_ms"]]),
                                "tpot_ms": percentiles([row["tpot_ms"] for row in rows]),
                                "e2e_ms": percentiles([row["elapsed_s"]*1000 for row in rows]),
                                "gpu": sample_gpu(gauge) if gauge else [], "raw": rows})
        print(f"batch {batch}, {data['batches'][-1]['output_tokens_per_second']:.1f} output tok/s",
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
