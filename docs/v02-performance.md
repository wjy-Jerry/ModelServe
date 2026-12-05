# Inference and GPU profiling report

## Method

The v0.2 comparison uses the Qwen2.5-0.5B-Instruct checkpoint at `7ae557604adf67be50417f59c2c2f167def9a775` on one RTX 4060 Laptop GPU. llama.cpp uses the F16 GGUF conversion of that checkpoint. Its casting rules preserve small tensors in FP32, so the numeric representation does not match PyTorch for every tensor. All adapters consume the same explicit prompt token IDs, use greedy decoding, suppress EOS, verify actual output length and exclude warm-ups. The workload file SHA is stored in every result. No external inference API participates.

Each condition has three 16-request repeats. Uniform closed-loop traffic uses 128 input and 32 output tokens at 1 or 4 clients. The open-loop condition schedules five arrivals per second with an equal mix of 128, 256, 1,024 and 1,536 input tokens and differing output lengths. The load generator retains scheduled-arrival lag, request failures and device-level NVIDIA utilization and memory snapshots.

TTFT here means the first nonempty text event. Raw token arrivals are timed separately when a backend supplies token IDs. ITL only includes adjacent singleton token events and true TPOT is reported only when the wire events account for every generated token. Client arrival through first visible content must be at most 300 ms and arrival through completion at most 1,500 ms to count in SLO goodput. Reported P95/P99 represent each short repeat. With 16 samples P99 is the maximum, and the result should be interpreted along with all raw trials.

## Windows-native control runs

Median across the three trial summaries. The serial Transformers adapter runs one model generation at a time. llama.cpp uses four engine slots.

![Runtime throughput and SLO goodput. Bars show repeat medians and error bars span the minimum and maximum measured repeats.](../evidence/v02/benchmark/comparison.png)

| Engine and scenario | Output tok/s | P95 TTFT ms | P95 E2E ms | SLO req/s |
|---|---:|---:|---:|---:|
| llama.cpp, 1 client | 169.32 | 17.22 | 194.64 | 5.29 |
| llama.cpp, 4 clients | 501.79 | 32.82 | 264.11 | 15.68 |
| llama.cpp, mixed 5 arrivals/s | 195.66 | 70.91 | 550.78 | 4.89 |
| Transformers, 1 client | 40.29 | 55.85 | 849.47 | 1.26 |
| Transformers, 4 clients | 40.31 | 2,492.59 | 3,261.53 | 0.08 |
| Transformers, mixed 5 arrivals/s | 37.08 | 13,462.06 | 14,253.67 | 0.06 |

The mixed scenario shows why reporting throughput alone misses queued requests and SLO failures. The serial server builds a backlog at five arrivals per second. The four-slot runtime completed nearly every offered request within both thresholds. This compares complete serving configurations, including HTTP implementations, scheduling policy, kernel choices and weight layout. The fixed-batch offline Transformers study in v0.1 remains a separate control. [Raw results and chart](../evidence/v02/benchmark/)

## vLLM on WSL2

vLLM 0.10.2 ran in an isolated Ubuntu 24.04 WSL2 environment with Python 3.12.3, PyTorch 2.8.0 and CUDA 12.8. Windows driver 572.83 exposed the laptop RTX at compute capability 8.9. The run used the V1 scheduler, FP16, four active-sequence slots, 3,072 context tokens, a 512-token scheduler budget for chunked prefill, eager execution and prefix caching disabled. Windows-origin benchmark requests reached the WSL endpoint through the local forwarding path. vLLM logged its WSL pinned-memory fallback.

| Scenario | Output tok/s | P95 TTFT ms | P95 E2E ms | SLO req/s |
|---|---:|---:|---:|---:|
| 1 client | 105.89 | 26.91 | 338.64 | 3.31 |
| 4 clients | 381.78 | 38.10 | 344.46 | 11.93 |
| Mixed 5 arrivals/s | 171.50 | 155.48 | 1,125.11 | 4.29 |

All 144 scored vLLM requests reached the exact output budget. The default 56% memory setting reserved 19,096 blocks of 16 tokens each. **305,536 × 12,288 = 3,754,430,464 bytes**, equal to the reported KV reservation. Four maximal contexts need 12,288 live tokens before page rounding. The reservation therefore leaves substantial headroom and inflates whole-device memory to about 4,763 MiB in this configuration. The logs also report 0.93 GiB of weights, activation and non-Torch accounting, and zero CUDA Graph memory in eager mode.

The same four-client load was rerun with an explicit **256 MiB KV pool** and identical generation and scheduler settings. vLLM reported 21,840 available token slots after block rounding. All 48 requests completed. Peak sampled whole-device VRAM dropped from **4,763 to 1,447 MiB**. Median throughput was 381.78 versus 385.24 output tok/s and median P95 end-to-end latency was 344.46 versus 349.76 ms. The measurements demonstrate lower reserved memory at this tested load. Throughput differences are small relative to repeat variability. The tuned case is reproducible by appending `--kv-cache-memory-bytes 268435456` to `scripts/vllm_wsl.sh <checkpoint>`.

The Windows versus WSL comparison includes different driver interfaces, kernels, inference schedulers and runtime settings. These data measure the tested system configurations. The tests did not isolate OS effects or establish a general engine ranking. [Startup record and raw requests](../evidence/v02/benchmark/)

SGLang 0.5.4 was attempted in a separate virtual environment. The resolver could not obtain its transitive `apache-tvm-ffi==0.1.0b15` requirement, including an explicit prerelease attempt on the official index. A public mirror also redirected the package fetch to a source returning 403. No SGLang timing is included. [Setup attempts](../evidence/v02/environment/)

To reproduce the vLLM run, create an isolated Linux filesystem virtual environment with WSL Python 3.12 and install the pinned vLLM 0.10.2 and Transformers 4.57.6 packages there. Torch 2.8.0 and CUDA 12.8 were resolved as runtime dependencies. Keep the Hugging Face checkpoint on local storage, then run:

```bash
mkdir -p runtime
bash scripts/vllm_wsl.sh /path/to/pinned/qwen 2>&1 | tee runtime/vllm-startup.log
```

From a separate terminal, run the normalized HTTP benchmark against port 18092. Preserve the same workload file across backends. Set `--concurrency 1` or `--concurrency 4` for closed-loop runs and `--rate 5 --workload-name mixed` for the scheduled run.

```bash
python -m modelserve.compare --engine vllm --engine-host 'WSL2 Ubuntu 24.04' \
  --url http://127.0.0.1:18092 --revision 7ae557604adf67be50417f59c2c2f167def9a775/FP16 \
  --engine-log runtime/vllm-startup.log --workload evidence/v02/benchmark/workload.json \
  --concurrency 4 --out runtime/vllm-c4.json
```

## Prefill, decode and memory profile

Windows profiling used PyTorch 2.9.1+cu128 and CUDA Events. A distinct instrumented repeat captured 6,929 CUDA events with PyTorch Profiler and preserved a compressed Chrome trace. The event timings bracket GPU-stream work and may include submission gaps. The synchronized host wall clock includes dispatch and waiting. Kernel activity and host attribution come from the operator trace, where overlapping and nested attributions should not be added.

| Input tokens | Prefill CUDA ms | Prefill wall ms | Decode CUDA ms/token | Decode wall ms/token | Prefill KV bytes |
|---:|---:|---:|---:|---:|---:|
| 128 | 26.55 | 26.58 | 22.90 | 22.93 | 1,572,864 |
| 512 | 36.17 | 36.21 | 22.19 | 22.23 | 6,291,456 |
| 1,536 | 220.45 | 220.55 | 22.52 | 22.55 | 18,874,368 |

Prefill latency grew materially with the longer prompt, while median cached decode stayed near 22–23 ms per token in the measured range. The trace includes GEMM, batched matrix multiplication, copy and elementwise operations. The observed prefill workloads can use wider matrix products. Decode executes small steps and repeatedly reads parameters and KV. The trace has no hardware DRAM counters, so it does not establish a bandwidth roofline or causal saturation threshold.

With 24 layers, 2 KV heads, 64 elements per head and 2 bytes per FP16 element, K plus V requires **12,288 bytes/token** for this batch-one configuration. Direct PyTorch cache tensor storage matched that formula before and after 20 decode steps. Total allocator use was larger and included weights, activation temporaries, CUDA workspaces and allocator effects. An inference engine that reserves capacity in advance reports a pool or blocks plus workspaces, rather than just live KV tensors. [Event data, operator table and trace](../evidence/v02/profile/)

## Standalone RMSNorm kernel

The Triton implementation reduces one row in FP32 and writes FP16 output. Five CUDA Event timing trials each enqueue 200 launches after warm-up. The comparison includes eager PyTorch dispatch and output allocation and uses a preallocated Triton output buffer. All four shapes passed elementwise comparison with relative and absolute tolerance 0.003. The maximum observed absolute difference was 0.001953125.

| Input shape | PyTorch eager median µs | Triton median µs |
|---|---:|---:|
| 128 × 896 | 60.87 | 13.07 |
| 1,024 × 896 | 84.39 | 13.18 |
| 128 × 4,096 | 65.73 | 13.29 |
| 1,024 × 4,096 | 307.87 | 79.81 |

This microbenchmark does not substitute the kernel into any serving engine. The Ubuntu WSL image lacked Python include headers, so the local compiler used headers extracted into the experiment directory. [Kernel source](../scripts/rmsnorm_triton.py) · [Raw trials](../evidence/v02/profile/rmsnorm.json)

## Engine mechanisms

- The vLLM V1 scheduler tracks computed and remaining tokens and passes an iteration budget to the KV cache manager. Paged KV blocks support request growth and efficient reuse. With chunked prefill, a prompt above the configured token budget spans scheduler steps. Prefix reuse changes the prefill work given repeated token prefixes. CUDA Graph capture reduces repeated CPU launch overhead for supported decode shapes and adds startup and memory costs. [vLLM 0.10.2 scheduler](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py) · [Engine flags](https://docs.vllm.ai/en/v0.10.2/configuration/engine_args.html)
- SGLang matches reusable prefixes through its radix cache and accounts for active/cache-owned physical KV locations. Its scheduler makes the batching and chunking decisions. [SGLang v0.5.4 scheduler](https://github.com/sgl-project/sglang/blob/v0.5.4/python/sglang/srt/managers/scheduler.py) · [Radix cache](https://github.com/sgl-project/sglang/blob/v0.5.4/python/sglang/srt/mem_cache/radix_cache.py)
- llama.cpp's server accumulates work from slots and can reuse existing prompt state. Its F16 control uses prompt reuse disabled. Transformers provides DynamicCache and readable eager generation behavior. [llama.cpp b13004 server](https://github.com/ggml-org/llama.cpp/blob/b13004/tools/server/server-context.cpp) · [Transformers cache documentation](https://huggingface.co/docs/transformers/en/kv_cache)

Changes to ModelServe are the load generator, trace extraction, service controls and standalone RMSNorm experiment. Inference engines provide their existing scheduling, cache and CUDA optimizations.
