"""Measure fused residual-add RMSNorm against preallocated two-kernel CUDA control."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

from scripts.rmsnorm_triton import rmsnorm


@triton.jit
def fused(x, residual, weight, summed, output, rows: tl.constexpr,
          width: tl.constexpr, block: tl.constexpr, tile: tl.constexpr, eps: tl.constexpr):
    row = tl.program_id(0) * tile + tl.arange(0, tile)
    col = tl.arange(0, block)
    offsets = row[:, None] * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    left = tl.load(x + offsets, valid, other=0).to(tl.float32)
    right = tl.load(residual + offsets, valid, other=0).to(tl.float32)
    # Round on the same boundary as torch.add followed by RMSNorm in activated dtype.
    added = (left + right).to(summed.dtype.element_ty)
    tl.store(summed + offsets, added, valid)
    value = added.to(tl.float32)
    w = tl.load(weight + col, col < width, other=0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(value * value, 1) / width + eps)
    tl.store(output + offsets, value * scale[:, None] * w[None, :], valid)


def event_time(operation, count):
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(count):
        operation()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / count


def measure(calls, iterations):
    times = {name: {"eager_us": [], "graph_us": []} for name in calls}
    graphs = {}
    for name, call in calls.items():
        for _ in range(10):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32):
                call()
        graphs[name] = graph
    names = list(calls)
    for trial in range(7):
        for name in names[trial % len(names):] + names[:trial % len(names)]:
            times[name]["eager_us"].append(event_time(calls[name], iterations))
            times[name]["graph_us"].append(event_time(graphs[name].replay, max(5, iterations // 8)) / 32)
    return times


def benchmark(rows, width, dtype, iterations):
    value = torch.randn((rows, width), device="cuda", dtype=dtype)
    residual = torch.randn_like(value)
    value[0].mul_(.001)
    residual[0].mul_(.001)
    weight = torch.randn(width, device="cuda", dtype=dtype)
    sum_buffer, output = torch.empty_like(value), torch.empty_like(value)
    expected_sum = value + residual
    floats = expected_sum.float()
    expected = (floats * torch.rsqrt(floats.square().mean(-1, keepdim=True) + 1e-5) * weight.float()).to(dtype)
    columns = triton.next_power_of_2(width)

    def baseline():
        torch.add(value, residual, out=sum_buffer)
        rmsnorm[(rows,)](sum_buffer, weight, output, width, columns, 1e-5)

    def variant(tile, warps):
        def launch():
            fused[(triton.cdiv(rows, tile),)](
                value, residual, weight, sum_buffer, output, rows, width, columns, tile, 1e-5,
                num_warps=warps,
            )
        return launch

    calls = {"two_kernels": baseline}
    for tile in (1, 2, 4):
        for warps in (4, 8):
            calls[f"tile{tile}_warps{warps}"] = variant(tile, warps)
    observed = {}
    for name, call in calls.items():
        call()
        torch.testing.assert_close(sum_buffer, expected_sum, atol=0, rtol=0)
        torch.testing.assert_close(output, expected, atol=.004 if dtype == torch.float16 else .025,
                                   rtol=.003 if dtype == torch.float16 else .008)
        observed[name] = {"max_abs_error": (output - expected).abs().max().item()}
    for name, samples in measure(calls, iterations).items():
        observed[name].update({key: {"trials": value, "median": statistics.median(value)}
                               for key, value in samples.items()})
    size = rows * width * value.element_size()
    return {"rows": rows, "width": width, "dtype": str(dtype),
            "logical_activation_bytes": {"fused": 4 * size, "two_kernels": 5 * size},
            "variants": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(37)
    observations = [benchmark(rows, width, dtype, args.iterations)
                    for dtype in (torch.float16, torch.bfloat16)
                    for rows, width in ((1, 896), (4, 896), (129, 896), (512, 896), (1024, 4096))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                                    "torch": torch.__version__, "triton": triton.__version__,
                                    "observations": observations}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
