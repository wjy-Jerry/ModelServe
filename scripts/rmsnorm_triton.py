"""A standalone row-wise RMSNorm kernel and PyTorch CUDA reference."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm(x, w, out, width: tl.constexpr, block: tl.constexpr, eps: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, block)
    valid = columns < width
    value = tl.load(x + row * width + columns, mask=valid, other=0).to(tl.float32)
    weight = tl.load(w + columns, mask=valid, other=0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(value * value, axis=0) / width + eps)
    tl.store(out + row * width + columns, value * scale * weight, mask=valid)


def speed(call, iterations=200):
    for _ in range(20):
        call()
    trials = []
    for _ in range(5):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            call()
        stop.record()
        stop.synchronize()
        trials.append(start.elapsed_time(stop) * 1000 / iterations)
    return {"median_us": statistics.median(trials), "trials_us": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(37)
    observations = []
    for rows, width in [(128, 896), (1024, 896), (128, 4096), (1024, 4096)]:
        value = torch.randn((rows, width), device="cuda", dtype=torch.float16)
        weight = torch.randn(width, device="cuda", dtype=torch.float16)
        output = torch.empty_like(value)
        eps = 1e-5

        def torch_call():
            return torch.nn.functional.rms_norm(value, (width,), weight, eps)

        def triton_call():
            rmsnorm[(rows,)](value, weight, output, width, triton.next_power_of_2(width), eps)

        triton_call()
        reference = torch_call()
        torch.testing.assert_close(output, reference, rtol=0.003, atol=0.003)
        observations.append({"rows": rows, "width": width, "rtol": 0.003, "atol": 0.003,
                             "max_abs_error": (output - reference).abs().max().item(),
                             "pytorch": speed(torch_call), "triton": speed(triton_call)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                                    "triton": triton.__version__, "dtype": "float16",
                                    "observations": observations}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
