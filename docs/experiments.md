# Single-GPU inference report

Experiments ran on 2026-12-05 on an NVIDIA GeForce RTX 4060 Laptop GPU with 8,188 MiB reported by NVIDIA, driver 572.83, and Windows. llama.cpp b13004 loaded all 25 layers on CUDA0 with four inference slots and a 4,096-token context budget per slot. The offline Transformers reference used PyTorch 2.9.1+cu128, Transformers 4.57.6 and FP16. Ubuntu 24.04 WSL2 exposed the same card. See [raw run evidence](../evidence/gpu/) and [compatibility notes](research.md).

![Measured throughput and latency on RTX 4060 Laptop GPU](../evidence/gpu/performance.png)

## Q4_K_M concurrency

The native `/completion` experiment uses 32 requests per condition, exactly 128 prompt token IDs and 64 output tokens per request, greedy decoding, EOS suppression, no prefix reuse and four excluded warm-up requests. Concurrency is the count of closed-loop client workers. Throughput is the entire wall-clock window. Latencies are per successful request. VRAM and utilization are sampled for the entire NVIDIA device.

| Concurrency | Output tok/s | Req/s | TTFT P95 (ms) | E2E P95 (ms) | GPU median utilization | Sampled peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 324.2 | 5.07 | 14.6 | 200.2 | 86% | 713 |
| 2 | 577.7 | 9.03 | 20.9 | 224.7 | 80% | 713 |
| 4 | 819.7 | 12.81 | 60.9 | 341.4 | 70% | 715 |
| 8 | 790.6 | 12.35 | 387.6 | 680.4 | 64% | 715 |
| 16 | 654.7 | 10.23 | 1,433.9 | 1,738.5 | 63% | 715 |
| 32 | 698.6 | 10.92 | 2,656.6 | 2,926.1 | 59% | 715 |

Four client workers delivered 2.53× the single-worker aggregate throughput. Above four, the best observed throughput did not improve and tail latency increased. Native TTFT includes HTTP and any slot wait. The engine did not expose per-request queue time through this API. At concurrency four, P95 ITL was 5.17 ms and P95 TPOT was 4.53 ms. At this sample size P99 is the largest observation and can be dominated by a single scheduling outlier.

## Prompt length, cache, and output length

| Input tokens | Prefix reuse | Output tokens | Output tok/s | P95 prefill ms | P95 TTFT ms |
|---:|---|---:|---:|---:|---:|
| 512 | Off | 64 | 652.2 | 86.1 | 101.7 |
| 512 | On | 64 | 625.0 | 19.1 | 219.4 |
| 2,048 | Off | 64 | 344.3 | 221.7 | 381.7 |
| 2,048 | On | 64 | 620.0 | 22.2 | 244.0 |
| 128 | Off | 32 | 647.6 | 25.0 | 94.8 |
| 128 | Off | 128 | 731.6 | 23.8 | 199.5 |

These cases used 24 requests at concurrency four. Cached runs share a token prefix with a short variable suffix. The 2,048-token case lowered P95 prefill from 221.7 to 22.2 ms and increased throughput 1.80× in this run. The 512-token case saw faster engine prefill alongside worse observed end-to-end and first-token latency. Slot reuse, batching, host timing and the finite sample affect those metrics. The long-output case yielded higher aggregate output tok/s alongside fewer requests/s (5.72 versus 20.24) and higher P95 E2E (750.6 versus 226.6 ms).

## Fixed batches, continuous scheduling, and weight precision

The exact 16 prompt token sequences in llama.cpp F16 and Transformers FP16 have the same SHA-256. Both tests use the same original Qwen checkpoint, greedy decoding and 128/64 input/output budgets. The GGUF conversion retains several small tensors in FP32 and uses a different runtime layout. Transformers measures synchronized in-process generation, while llama.cpp uses HTTP, per-request streaming and a four-slot scheduler. Simultaneous native requests and a fixed tensor batch are different scheduling treatments. This comparison characterizes the full runtime configurations.

| Runtime | Setup | Aggregate output tok/s |
|---|---|---:|
| Transformers FP16 | Fixed batches 1 / 2 / 4 / 8 | 40.9 / 79.3 / 162.5 / 319.5 |
| llama.cpp F16 | Client concurrency 1 / 4, cache off | 175.9 / 491.9 |
| llama.cpp locally quantized Q4_K_M | Client concurrency 4, same 16 requests as F16 | 673.4 |
| llama.cpp official Q4_K_M | Client concurrency 4, 32 requests | 819.7 |
| llama.cpp official Q8_0 | Client concurrency 4, 32 requests | 798.6 |

The Q4 and Q8 official artifacts used the same pinned GGUF publisher revision, token sequence hashes, generation settings and request count. Q4's CUDA model buffer was 373.73 MiB, Q8's 500.84 MiB and the locally converted F16 model's 942.43 MiB. Each engine reserved a 192 MiB CUDA KV buffer in this configuration. Whole-device peaks for Q4 and Q8 at concurrency four were 715 and 843 MiB. Q4's throughput lead over Q8 was modest in these single runs and should be interpreted alongside repeat measurements.

To isolate quantization, llama-quantize generated Q4_K_M from the exact tested F16 GGUF file. The 16-request workload hash, slots, cache setting and output budget were identical. Q4 delivered 673.4 versus 491.9 output tok/s, with P95 E2E of 384.9 versus 527.6 ms and sampled peak VRAM of 715 versus 1,301 MiB. This paired result is separate from the official artifact runs.

The eight paired quality prompts cover short arithmetic, simple factual retrieval and instruction following. Both the original F16 GGUF and its derived Q4_K_M scored 8/8 after trimming and normalization. The official Q4_K_M, official Q8_0 and Transformers FP16 samples also scored 8/8. Raw answers are preserved. This sample checks basic regression behavior and is too small for general accuracy or precision claims.

## Gateway admission, faults, and startup

| Client concurrency | Success | Output tok/s | P95 gateway wait | P95 client TTFT |
|---:|---:|---:|---:|---:|
| 8 | 32/32 | 554.4 | 505.4 ms | 715.4 ms |
| 32 | 20/32 | 365.2 | 2,689.7 ms | 3,227.2 ms |

The gateway allowed four active requests and sixteen queued requests. The 12 excess requests were rejected with 503 during the 32-worker burst. This experiment uses templated chat prompts, a maximum output budget, and the engine's default prefix-cache policy. Gateway TTFT uses the first nonempty text delta. Pure text SSE can combine or buffer multiple token emissions, so gateway ITL is omitted and its TPOT is a text-arrival estimate. Native ITL only uses adjacent singleton token events. Timeout and OOM rates were both zero for the load suite. Per-case success counts and failed response bodies are in the JSON files.

Decreasing the engine from four slots to two kept 4,096 context tokens per slot and cut the CUDA KV allocation from 192 to 96 MiB. With the same 32 native Q4 requests at client concurrency four, sampled peak VRAM fell from 715 to 617 MiB, throughput fell from 819.7 to 580.0 output tok/s, and P95 TTFT increased from 60.9 to 246.0 ms. These measurements show the storage and latency cost of engine capacity. The wire protocol does not expose engine queue time for those individual requests.

On launch, Q4 and Q8 were ready in roughly 1.1 s from process start. The first post-launch Q4 benchmark recorded a 30.0 ms TTFT, then 13.6 ms median over the three early requests. Transformers loaded Qwen in 1.07 s, then measured 483.7 ms TTFT on the first token generation and 27.6 ms on the warm repeat. These tests represent process restarts with the file cache in its ordinary state.

Live integration verified disconnect cleanup, idempotent replay, a context-overflow 400, and 503-to-200 recovery for both readiness and inference when the Q4 backend was stopped and restarted. A missing model file caused a nonzero engine exit. An isolated PyTorch process set its CUDA allocator cap to 1% of VRAM and reproduced an actual OOM while moving Qwen FP16 weights to CUDA. A CPU contract test verifies that an upstream OOM response becomes a sanitized gateway 503. Both are separate from the load statistics.

## Reproduce

1. Fetch the b13004 [release](https://github.com/ggml-org/llama.cpp/releases/tag/b13004) and the [official GGUF weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). Store weights outside the application repository.
2. Start `scripts/engine.ps1` with stderr redirected to a file. Start `modelserve serve` in a second shell. Run `scripts/gpu_suite.ps1 -EngineLog <log> -Revision 9217f5db79a29953eb74d5343926648285ec7e67/Q4_K_M` in a third.
3. For the CUDA Transformers baseline use Torch 2.9.1+cu128, Transformers 4.57.6 and [the pinned Safetensors model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). Run `python -m scripts.transformers_baseline --model-dir <weights-dir> --revision 7ae557604adf67be50417f59c2c2f167def9a775 --out runtime/transformers-fp16.json`. Use the same checkpoint with the pinned llama.cpp `convert_hf_to_gguf.py` and `--outtype f16` for the native same-checkpoint comparison.
4. Run `llama-quantize <input-f16.gguf> <output-q4.gguf> Q4_K_M 4` for same-file quantization. Run `python -m scripts.evaluate --url http://127.0.0.1:8080 --revision <model-version> --out runtime/quality.json` on each precision. Use `python -m scripts.plot_benchmarks` with Matplotlib to redraw the chart.

| Artifact | SHA-256 |
|---|---|
| Qwen Safetensors | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Official Q4_K_M | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Official Q8_0 | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| Locally converted F16 GGUF | `50a0f09cfb2b8b2743e2d9d846da0fd90cf9f0f8459bf93800e08c35b40fc3ce` |
| Q4_K_M derived from that F16 GGUF | `9adbff3dd9324bfd13bff013fea95ca7767e9d662f2fa313df75682caeeac806` |

## Limits

The suite characterizes a laptop under its current Windows driver and power state. It uses closed-loop rather than external arrival-rate load. More repetitions, mixed traffic and production SLOs would be needed for a capacity claim. Neither disaggregated prefill nor speculative decoding was benchmarked. The Docker Compose files describe the deployment topology. The same dashboard was exercised locally using the native Grafana and Prometheus binaries since the machine did not have a Docker engine.
