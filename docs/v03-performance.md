# Inference optimization experiments

Single RTX 4060 Laptop GPU, 8 GiB, WSL2 Ubuntu 24.04, CUDA 12.8, driver 572.83.
The engine matrix runs vLLM 0.10.2 with Torch 2.8.0 and the same FP16
Qwen2.5-0.5B-Instruct checkpoint on loopback. The
[source map](v03-scheduler.md) audits the serving code and the pinned vLLM
scheduler, cache and runner. The [historical index](../evidence/v03/historical-index.json)
fingerprints 105 unchanged evidence files. Use the
[reproduction commands](v03-reproduce.md) for the GPU and fault suites.

## Workload and acceptance

There are 144 requests in 48
synthetic Agent sessions, three turns each. Shared system prompts, deterministic
prior assistant and tool turns, and long/short output budgets of 48/12 tokens
exercise burst arrivals over 6.62 s. Prompt lengths
range from 240 to 1903
tokens. The trace is replayed unchanged within every compared arm and completed
requests must consume their full output budget. Greedy output may change as batch
geometry or kernels change. The quality check scores the expected leading ID and
also checks full generated token sequences against eager baseline repeat one where
the wire provides token IDs. This measures identifier extraction in forced-length
generations. Actual tool execution is outside this quality rubric.

SLO requires first visible SSE text within 300 ms of scheduled arrival and
completion within 1,500 ms. Goodput divides SLO-passing requests by elapsed trial
time. TTFT below includes backlog relative to scheduled arrival. TPOT uses
observed token IDs and omits streams without complete token timing. Latency
percentiles describe successful requests, so read them alongside completion.
Metrics use three short repeats per arm. The arms are sequential and susceptible to
host and WSL jitter. The 128-token arm is independently rerun after the other
experiments to investigate its unstable repeats.

The experiment is retained on its branch while the fixed burst trace misses its
latency targets on most requests. A policy replacement must improve overall
goodput on repeat trials and preserve the long-request tail. The gateway still
uses FIFO. The branch applies the verified Python 3.11 cancellation correction.

## Engine matrix

Numbers are medians of repeat summaries. Completion and SLO counts include
observed min/max in parentheses. Use the machine summary for P50, P95, P99,
error rate, GPU utilization, and cohort details.
[Raw requests, counters and logs](../evidence/v03) ·
[Machine summary](../evidence/v03/summary.json).

| Runtime setting | Completed / 144 | SLO / 144 | Output tok/s | Goodput req/s | TTFT P95 s | E2E P95 / P99 s | TPOT P95 ms | Peak MiB | Preemptions | Leading ID / 144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM eager, 512, 4 seqs, 256 MiB | 144 (144–144) | 4 (4–4) | 186.09 | 0.20 | 12.42 | 12.92 / 13.46 | 24.88 | 1589 | 0 | 106 |
| Prefix caching on | 144 (144–144) | 8 (8–8) | 286.58 | 0.61 | 5.83 | 6.05 / 6.47 | 16.31 | 1589 | 0 | 106 |
| Budget 128, initial | 121 (88–144) | 1 (0–1) | 60.21 | 0.02 | 39.65 | 40.91 / 43.01 | 65.04 | 1587 | 0 | 87 |
| Budget 128, separate rerun | 144 (144–144) | 1 (1–1) | 161.76 | 0.04 | 14.84 | 15.36 / 16.37 | 20.04 | 1587 | 0 | 106 |
| Budget 1,536 | 144 (144–144) | 4 (4–4) | 180.03 | 0.19 | 13.16 | 13.60 / 14.19 | 25.47 | 1637 | 0 | 106 |
| Budget 3,072 | 144 (144–144) | 4 (4–4) | 185.92 | 0.20 | 12.55 | 12.95 / 13.54 | 25.73 | 1737 | 0 | 106 |
| Chunking off, budget 3,072 | 144 (144–144) | 4 (4–4) | 188.20 | 0.20 | 12.27 | 12.67 / 13.30 | 25.37 | 1737 | 0 | 106 |
| KV pool 64 MiB | 144 (144–144) | 4 (4–4) | 149.31 | 0.16 | 16.75 | 17.31 / 18.33 | 30.51 | 1385 | 60 | 106 |
| KV pool 40 MiB | 138 (130–144) | 3 (0–4) | 68.98 | 0.07 | 41.63 | 42.09 / 44.39 | 55.10 | 1345 | 301 | 101 |
| Eight sequence slots | 144 (144–144) | 3 (3–3) | 238.30 | 0.19 | 7.79 | 8.55 / 9.06 | 34.61 | 1617 | 0 | 106 |
| Graph and compilation path | 144 (144–144) | 4 (4–4) | 202.32 | 0.22 | 10.89 | 11.36 / 11.85 | 23.35 | 1657 | 0 | 106 |
| Graph path plus prefix caching | 144 (144–144) | 8 (8–8) | 309.99 | 0.66 | 4.91 | 5.13 / 5.48 | 15.01 | 1669 | 0 | 106 |
| SGLang 0.5.5 comparator | 144 (144–144) | 4 (1–4) | 164.30 | 0.18 | 15.11 | 15.30 / 16.20 | — | 2883 | — | 106 |

![Repeat medians and range for throughput and P95 first visible text](../evidence/v03/agent-performance.png)

**Prefix caching.** The enabled arm reused 90.21%
of prompt tokens according to vLLM counter deltas. Compared with cache off,
median throughput rose from 186.09 to
286.58 output tokens/s. The leading-ID count stayed
at 106/144. Shared prefixes are
deliberately common in this workload. Workloads with shorter overlap or index eviction
may get a different result.

**KV capacity.** The 64 MiB pool recorded 60
preemptions per trial versus zero at 256 MiB. Device-wide sampled peak decreased by
204 MiB.
The smaller pool reduced headroom and throughput under this burst. Startup logs
show the allocated block pools and the per-iteration logs show high live occupancy.
At 40 MiB, the engine reclaimed even more pages. Some requests reached the
client deadline before completing, despite a still-lower sampled VRAM peak.

**Chunking and batch size.** The flag-only comparison uses two arms at a
3,072-token budget. Their throughput and tail differences were small on this
trace. Comparing chunking off to the 512-token baseline also changes the work
budget. The initial 128-token run showed substantial tail variability and
failed requests. The repeat records preserve results for both windows and
state how many requests contribute to the percentiles.

Eight active sequences improved throughput at the same 512-token budget, and
fewer requests met the latency SLO. The graph and compilation path increased
peak device memory. Combined with prefix reuse it took the median throughput
above 300 tokens/s, with the same eight SLO-qualified requests per repeat.

**SGLang.** The original 0.5.4 resolver still failed to obtain
`apache-tvm-ffi==0.1.0b15`. SGLang 0.5.5 resolved with its declared
Transformers 4.57.1. After adding an isolated Ubuntu libnuma and pointing
`CUDA_HOME` to the wheel-provided runtime, all three trials completed 144/144
requests with the same token input and FP16 checkpoint.
The attention implementation, pool sizing, engine versions and raw wire token
visibility differ. SGLang cells with missing token metrics are intentionally empty.
This is a comparison of running serving configurations.

## Length-aware admission

Both arms offer the same timeline to a four-slot, nonpreemptive dispatcher feeding
one vLLM engine. FIFO calls ModelServe's real `Admission` class in the replay
client. The comparison selects the minimum input length plus output budget
among requests already waiting. Neither experiment models global ordering of
the Redis polling queue. Dispatch lag counts toward the SLO.

| Client dispatch | All SLO / 144 | Goodput req/s | P95 short completion s | P95 long completion s | Short SLO | Long SLO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dispatch-fifo | 4 | 0.19 | 14.16 | 14.74 | 2 | 2 |
| dispatch-shortest | 48 | 2.32 | 1.29 | 16.46 | 45 | 2 |

An attractive overall goodput can coincide with a longer tail for long requests.
The value of the policy depends on which cohort absorbs overload. The new policy
remains a replay experiment and the gateway keeps FIFO.

## CUDA profiling

The vLLM worker profiler captures three isolated eager requests at a 3,072-token
iteration budget. With one output token, the trace represents prefill, sampling
and surrounding CPU work. The 17-output-token trace includes prefill and 16 decode
iterations. Activity sums overlap and are not elapsed latency. CPU runtime includes
API calls such as launches and waits.

| Trace | Input / output | Kernel count | GPU kernel activity ms | GPU copy activity ms | CUDA runtime activity ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill-short | 240 / 1 | 276 | 23.73 | 0.01 | 17.31 |
| prefill-long | 1903 / 1 | 276 | 153.28 | 0.01 | 146.86 |
| short-plus-decode | 240 / 17 | 4692 | 154.07 | 0.94 | 90.90 |

The longer prefill increased summed GPU kernel activity from
23.73 to
153.28 ms. Adding decode increased kernel
launch count from 276 to
4692 while repeatedly introducing host-side
submission, sampling and bookkeeping. Copy activity was measured by the trace.
Hardware DRAM transactions and causal memory-bandwidth saturation were outside
the collected counters. Inspect the operator and runtime rankings before
attributing a hotspot to compute, memory movement or synchronization.
[CUDA traces](../evidence/v03/traces) · [Activity breakdown](../evidence/v03/profile-report.json).

In long prefill, CPU time attributed to `cudaMemcpyAsync` summed to 143.99 ms,
while recorded GPU copy activity summed to 12.8 µs.
The CPU call duration can include staging and waiting for earlier work. Treating
it as device copy-engine time would overstate actual transfer activity.

The follow-up capture enables the engine's custom scopes. It exposes distinct
host Forward, Sample and Bookkeep intervals. These host annotations enclose
dispatch and any blocked time and can overlap the device activity above.

| Scoped trace | Preprocess ms | Forward ms | Sample ms | Bookkeep ms |
| --- | ---: | ---: | ---: | ---: |
| prefill-short | 2.33 | 12.80 | 0.22 | 12.43 |
| prefill-long | 2.06 | 14.20 | 0.31 | 140.04 |
| short-plus-decode | 20.16 | 354.77 | 4.59 | 33.13 |

[Scoped capture details](../evidence/v03/profile-scoped-report.json).

## Fused residual-add RMSNorm

The fused Triton program loads the activation and residual in contiguous rows, adds
and rounds them to the activation dtype, writes the residual result, reduces in
FP32, and stores the normalized output. It reuses the rounded value in registers
rather than reading it in a second kernel. The two-kernel control preallocates
both intermediates and uses the existing Triton RMSNorm. Logical activation
traffic drops from five to four tensor traversals. That model excludes cached
weight reads, compiler spills, and DRAM transaction effects.

Seven rotated CUDA Event trials per configuration track eager launches and
32-operation CUDA Graph replays. The tables choose the fastest graph median
within each measured shape and dtype. That is a per-shape tuning result,
with all trials and numerical errors in the raw file.

| Dtype | Rows × width | Two-kernel graph µs | Best fused graph µs | Tile and warps | Graph speedup |
| --- | ---: | ---: | ---: | --- | ---: |
| float16 | 1 × 896 | 4.374 | 2.322 | tile1_warps4 | 1.88× |
| float16 | 4 × 896 | 4.244 | 2.332 | tile1_warps8 | 1.82× |
| float16 | 129 × 896 | 5.558 | 3.210 | tile1_warps4 | 1.73× |
| float16 | 512 × 896 | 9.748 | 6.746 | tile1_warps4 | 1.45× |
| float16 | 1024 × 4096 | 58.006 | 48.692 | tile1_warps8 | 1.19× |
| bfloat16 | 1 × 896 | 4.384 | 2.336 | tile1_warps4 | 1.88× |
| bfloat16 | 4 × 896 | 5.688 | 3.190 | tile1_warps8 | 1.78× |
| bfloat16 | 129 × 896 | 6.778 | 3.956 | tile1_warps4 | 1.71× |
| bfloat16 | 512 × 896 | 9.936 | 6.846 | tile1_warps4 | 1.45× |
| bfloat16 | 1024 × 4096 | 58.422 | 49.908 | tile1_warps8 | 1.17× |

FP16 and BF16 result tensors passed elementwise checks against FP32 reduction
with activation-dtype residual rounding. The kernel remains standalone, and
the engine matrix uses upstream vLLM kernels.
[Source](../scripts/fused_residual_norm.py) · [Operator measurements](../evidence/v03/fused-norm.json).

## Resource consistency

The live fault suite runs two gateway processes with real Redis and PostgreSQL
and a controlled upstream SSE fixture. An early client disconnect closed the
upstream stream and left zero leases and pending reservations. During overload,
the six contenders received `[503, 503, 503, 503, 503, 504]`. During each
store outage liveness stayed 200, readiness became 503, and new inference
returned 503. Both paths recovered after store restart.

After a forced worker exit, the surviving instance accepted work again after
6.92 s. The expired request
became `uncertain`, retained its eight-token reservation and returned 409 on replay.
The Redis slot count and PostgreSQL pending count returned to zero after
reconciliation. This is deliberate conservative accounting for a crashed worker.

The Python 3.11 boundary test reproduced cancellation being swallowed as the
FIFO future handed off a slot. The prior implementation left active capacity
at one. After switching to an explicit asyncio timeout scope around the future,
the same test propagated cancellation and returned capacity to zero. The two-gateway
fault suite was repeated after the correction.
[Fault records](../evidence/v03/fault-results.json) ·
[Before](../evidence/v03/logs/v03-fifo-race-before.log) ·
[After](../evidence/v03/logs/v03-fifo-race-after.log).
