# ModelServe scheduling and vLLM V1 source map

The experimental branch forks the v0.2 freeze documentation commit
`217b0129a08d9e3c02a94ba053e4c7b7ead1155a`. The immutable baseline release tag
`v0.2.0-rc.1` identifies `a3606c4e7b282fde25a0fb69b6a1e3aa74fb82fb`.
The engine under study is vLLM **0.10.2** in V1 mode with Qwen2.5-0.5B-Instruct
revision `7ae557604adf67be50417f59c2c2f167def9a775`.

## Ownership and historical evidence

| Component | Owner and scope |
| --- | --- |
| [gateway.py](../modelserve/gateway.py) | Reserves accounting and idempotency before local admission, then acquires a shared lease. It closes the upstream SSE iterator on disconnect and uses shielded cleanup to settle usage. Its queue header measures local plus shared admission. |
| [admission.py](../modelserve/admission.py) | FIFO within one process and model. A future inherits the released capacity; if cancellation races that handoff, its cancellation handler releases the capacity again. |
| [distributed.py](../modelserve/distributed.py) | Redis uses its server clock for atomic fixed-window limits and sorted-set leases. Cross-instance lease acquisition polls and does not imply globally strict FIFO. PostgreSQL fences quota settlement on a pending row and live deadline. Crash reconciliation conservatively retains the reservation. |
| [gpu.py](../modelserve/gpu.py) | Samples device-wide nvidia-smi occupancy and utilization. Per-request allocations and hardware DRAM transactions need different instrumentation. |
| [vLLM launcher](../scripts/vllm_wsl.sh) | Historical preset uses eager FP16, four sequences, context 3,072, budget 512, and prefix caching disabled. The experiment varies one mechanism at a time where the validator permits it. |
| [RMSNorm](../scripts/rmsnorm_triton.py) | Historical single-row Triton experiment times kernel launches with GPU-stream events. The new fused experiment compares it with a preallocated two-kernel control. |

The v0.1 evidence covers Windows llama.cpp and Transformers, quantization,
prefix controls, concurrency, startup, OOM and outages.
Its [report](experiments.md) and [raw files](../evidence/gpu) document distinct
weight formats and pacing. The v0.2 [benchmark](v02-performance.md) fixes the
checkpoint and explicit token IDs across engine adapters, compares serial and
four-slot traffic, and records a 256 MiB vLLM pool reducing device-wide peak
from about 4,763 to 1,447 MiB with similar throughput. Those experiments use
different inputs and arrival processes from this branch. The v0.2
[profiling](../evidence/v02/profile), [quality](../evidence/v02/quality),
[service faults](../evidence/v02/distributed) and
[environment failures](../evidence/v02/environment) remain the historical controls.

## Iteration scheduling and continuous batching

[Scheduler.schedule](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py#L177)
tracks computed tokens against known tokens and assigns a fresh token budget on
every iteration. It first walks running requests and allocates slots for the
new work. If allocation fails, the FCFS policy preempts from the tail of the
running list. The preempted request releases KV resources, resets computed
progress, and moves back to the waiting queue. Priority scheduling changes
the victim rule. The waiting pass checks sequence-slot availability and
coordinates local prefix hits with KV allocation before moving a request
into the active set.

[GPUModelRunner._update_states](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L491)
adds and removes requests from the persistent batch. Its
[input preparation](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L862)
flattens the scheduled token work and constructs positions and block metadata.
The [execution path](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L2000)
runs the model and samples results. Timing one HTTP call includes scheduling,
transport, decoding, detokenization and buffering as well as GPU work.
[Scheduler.update_from_output](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py#L862)
updates request state and handles completions. Active sequences can change
at every iteration. This makes continuously scheduled batches different from
a static client-side batch and from a gateway's concurrency guard.

[GPUModelRunner._bookkeeping_sync](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L1868)
discards sampled output for requests partway through a prefill. In the
synchronous scheduler path it reads sampled token IDs through
[`_to_list`](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L3729),
which uses a pinned host copy and a CUDA event wait before reading the result.
The purpose is to avoid synchronizing an entire stream for that host read.
The profiler exposes host-side wait calls separately from their associated GPU
copy and kernel activity.

## Chunked prefill and token budget

The [waiting branch](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py#L414)
considers the outstanding tokens after cached progress. An eligible long prompt
can take the remaining iteration budget, then continue in the next iteration.
Running requests are assigned tokens first. Small budgets can reduce the length
of a single prefill step and add more scheduling, launch, and kernel work per
prompt. Larger budgets increase work per step and can delay visible decode
tokens during a large prefill. With chunking disabled, a waiting request whose
remaining work exceeds the iteration budget is skipped for that round.
The [argument validator](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/config/scheduler.py#L251)
requires at least the full context budget for the disabled case. Consequently
the isolated flag comparison uses budget 3,072 in both arms. The 128, 512 and
1,536 arms measure the budget at a fixed enabled setting.

## KV pages, reuse and pressure

[KVCacheManager.get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/kv_cache_manager.py#L153)
looks up completed pages, bounding the hit so the request still has work for
producing logits. The [block hash](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/kv_cache_utils.py#L539)
includes parent hash, tokens and identity inputs such as configured salts.
Sharing a substring or matching only the request suffix provides no prefix hit.
[allocate_slots](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/kv_cache_manager.py#L192)
compares required slots with the free page budget and touches already computed
blocks before allocating new blocks. [BlockPool](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/block_pool.py#L101)
indexes full blocks by hash. A reusable block can sit in the free queue with
zero live references. A hit removes it from that queue when necessary, while
allocation may evict an unreferenced cached page. Internally this is physical
page reuse across logical request sequences. Capacity, instantaneous live pages
and accumulated cache-hit tokens measure different quantities.

For this FP16 checkpoint, K plus V is
(2 × 24 × 2 × 64 × 2 = 12,288) bytes per token. Sixteen-token pages require
196,608 bytes, excluding page metadata, model weights, workspaces and graphs.
The nominal 256 MiB, 64 MiB, and 40 MiB pools therefore hold about 21,840,
5,456, and 3,408 token slots before engine-specific reservation effects.
Only the startup log and counters establish actual capacity and preemptions.
The versioned [metrics logger](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/metrics/loggers.py#L251)
exports prefix queries and hits in **tokens**, so reports use counter deltas
rather than treating the ratio as a fraction of requests.

```mermaid
flowchart LR
  A[Agent trace] --> B[ModelServe local FIFO and shared lease]
  B --> C[vLLM scheduler]
  C --> D[KV manager and block pool]
  C --> E[Persistent GPU batch]
  D --> E
  E --> F[SSE tokens]
  B --> R[Redis admission]
  B --> P[PostgreSQL accounting]
```

The direct engine matrix isolates the path from the replay client to vLLM.
The dispatch experiment controls which request joins the same GPU engine.
The resource fault harness exercises the deployed gateway path using real
Redis and PostgreSQL plus a controlled SSE backend. Fault timing from that
fixture is excluded from inference performance statistics.
