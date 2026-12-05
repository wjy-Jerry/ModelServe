"""Measure Qwen prefill and cached decode with CUDA events and PyTorch Profiler."""
import argparse
import gzip
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def measure(name, function):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    host = time.perf_counter()
    begin.record()
    with torch.profiler.record_function(name):
        result = function()
    end.record()
    end.synchronize()
    return result, {"cuda_ms": begin.elapsed_time(end),
                    "synchronized_wall_ms": (time.perf_counter() - host) * 1000}


def cache_info(cache):
    tensors = [tensor for layer in cache.layers for tensor in (layer.keys, layer.values)]
    logical_bytes = sum(x.numel() * x.element_size() for x in tensors)
    storage = {(x.untyped_storage().data_ptr(), x.untyped_storage().nbytes()) for x in tensors}
    return {"logical_bytes": logical_bytes, "tensor_storage_bytes": sum(n for _, n in storage),
            "first_k_shape": list(tensors[0].shape)}


def exercise(model, input_ids, steps):
    torch.cuda.reset_peak_memory_stats()
    output, prefill = measure("modelserve::prefill",
                              lambda: model(input_ids=input_ids, use_cache=True, logits_to_keep=1))
    cache = output.past_key_values
    after_prefill = cache_info(cache)
    decode = []
    for _ in range(steps):
        previous = output
        def step():
            token = previous.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)

        output, ms = measure("modelserve::decode", step)
        cache = output.past_key_values
        decode.append(ms)
    return {"prefill": prefill, "decode": decode, "after_prefill": after_prefill,
            "after_decode": cache_info(cache), "torch_peak_allocator_bytes": torch.cuda.max_memory_allocated(),
            "torch_reserved_bytes": torch.cuda.memory_reserved()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                               dtype=torch.float16).to("cuda").eval()
    text = "Each inference request includes a sequence of tokens before generation begins. " * 250
    ids = tokenizer.encode(text, add_special_tokens=False)
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2
    records = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs = {n: torch.tensor([ids[:n]], device="cuda") for n in (128, 512, 1536)}
    profiled = {}
    with torch.inference_mode():
        exercise(model, inputs[128], 8)
        for n, input_ids in inputs.items():
            rows = [exercise(model, input_ids, args.steps) for _ in range(args.repeats)]
            records[n] = {
                "prefill_cuda_ms_median": statistics.median(row["prefill"]["cuda_ms"] for row in rows),
                "decode_cuda_ms_median": statistics.median(
                    step["cuda_ms"] for row in rows for step in row["decode"]
                ),
                "prefill_wall_ms_median": statistics.median(
                    row["prefill"]["synchronized_wall_ms"] for row in rows
                ),
                "decode_wall_ms_median": statistics.median(
                    step["synchronized_wall_ms"] for row in rows for step in row["decode"]
                ),
                "theoretical_prefill_kv_bytes": per_token * n, "rounds": rows,
            }
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as profiler:
                exercise(model, inputs[512], 4)
            events = profiler.key_averages()
            profiled["operator_table"] = events.table(sort_by="self_cuda_time_total", row_limit=20)
            profiled["cuda_events"] = sum(str(event.device_type).endswith("CUDA") for event in profiler.events())
            trace = args.out.with_name("torch-trace.json")
            profiler.export_chrome_trace(str(trace))
            # Keep the events and remove host filesystem paths from the published trace.
            import re
            raw = re.sub(r'(/mnt/[a-z]/|/tmp/)[^"\n]*', '<local-path>',
                         trace.read_text(encoding="utf-8"))
            trace.with_suffix(".json.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
            trace.unlink()
        except (RuntimeError, ValueError) as error:
            profiled["error"] = str(error)
    data = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "kv_bytes_per_token": per_token,
            "records": records, "profiler": profiled}
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print({k: (v["prefill_cuda_ms_median"], v["decode_cuda_ms_median"]) for k, v in records.items()})


if __name__ == "__main__":
    main()
