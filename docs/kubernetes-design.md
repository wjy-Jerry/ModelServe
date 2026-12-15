# ModelServe Kubernetes design and audit

The branch starts from the audited inference branch at
`d0254f9a595a68c8462b250c3372a96f645b9922`. The remote history included
`main`, advanced serving and inference experiments, plus v0.1 and v0.2
candidate tags. The [historical matrix](v03-performance.md) measures 6,480
offered requests on one WSL2 RTX 4060. Prefix caching improved throughput
from 186.1 to 286.6 output tokens/s in that workload. The 64 MiB KV pool
caused 60 preemptions per repeat. Length-first dispatch improved goodput
and worsened the long cohort's tail. The [state fault artifacts](../evidence/v03)
record cancellation, lease expiry, store recovery, and a Python 3.11 handoff fix.

The audit separates process-local FIFO and circuit handling in
[admission.py](../modelserve/admission.py), transport and usage settlement in
[gateway.py](../modelserve/gateway.py), and atomic shared leases and reservations
in [distributed.py](../modelserve/distributed.py). The new controller adds workload
ownership and discovery. The new router makes instance selection after the Gateway
has applied request policy. The original GPU launch, raw results and Triton kernel
experiments remain available.

## Upstream implementation comparison

| System | Relevant implementation | Boundary in this branch |
| --- | --- | --- |
| llm-d | Router and KV indexer split request/endpoint scoring from runtime cache knowledge. The indexer can build state from engine events and maintain per-block placement. | Endpoint discovery is Kubernetes-native. Bounded per-process affinity remembers successful prefixes. There is no engine KV event subscription or shared block index. [Router](https://github.com/llm-d/llm-d-router) · [KV indexer](https://github.com/llm-d/llm-d/blob/main/docs/architecture/advanced/kv-management/kv-indexer.md) |
| vLLM Production Stack | Helm composes engines and a router. Its configuration distinguishes round-robin, prefix-aware and KV-aware policies and stat scraping. | The chart orchestrates this Operator and the existing Gateway. Candidate selection and queues are implemented locally. Upstream vLLM still performs continuous batching and KV allocation. [Chart interface](https://github.com/vllm-project/production-stack/blob/main/helm/README.md) · [Router](https://github.com/vllm-project/production-stack/blob/main/src/vllm_router/README.md) |
| SGLang | Router admission and cache-aware worker selection are separate from the worker's RadixAttention cache. An observed request prefix and a resident KV page are different signals. | The Router can send OpenAI-compatible traffic to either worker. Prefix hints are bounded SHA-256 summaries rather than a radix tree of engine state. [Router architecture](https://github.com/sgl-project/sglang/blob/main/sgl-router/ARCHITECTURE.md) · [Runtime radix cache](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/mem_cache/radix_cache.py) |
| KServe | `LLMInferenceService` resolves serving templates and coordinates runtime dependencies, including Gateway resources and inference routing. | Two focused CRDs and one namespace. No KServe runtime resolution, multi-node model sharding, or rollout traffic splitting. [LLMInferenceService dependencies](https://github.com/kserve/website/blob/main/versioned_docs/version-0.18/model-serving/generative-inference/llmisvc/llmisvc-dependencies.md) · [Runtime templates](https://github.com/kserve/kserve/blob/master/charts/kserve-runtime-configs/files/llmisvcconfigs/resources.yaml) |
| Gateway API Inference Extension | An inference pool names eligible endpoints and a picker specializes endpoint selection for inference traffic. | Uses native EndpointSlices and its own HTTP service. Gateway API and EPP conformance are outside its API contract. [Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) |

## Reconciliation and request path

```mermaid
flowchart LR
  Client --> Gateway[Existing FastAPI Gateway]
  Gateway --> Redis
  Gateway --> PostgreSQL
  Gateway --> Router[Go router]
  IS[InferenceService] --> Operator[Kubebuilder controllers]
  MD[ModelDeployment] --> Operator
  Operator --> Deploy[Deployment and Service]
  Deploy --> Slice[Ready EndpointSlices]
  Slice --> Router
  Operator --> Router
  Router --> CPU[Controlled worker Pods]
  Router --> CUDA[One WSL CUDA vLLM worker]
  Gateway --> OTel[OTLP collector]
  Router --> OTel
  CPU --> OTel
  Gateway --> Metrics[Prometheus and Grafana]
  Router --> Metrics
  CPU --> Metrics
```

`ModelDeployment` chooses a managed Deployment or a probed external worker.
The reconciler owns its child objects and declines name collisions. Kubernetes
owns rollout, Pod recovery and probe state. CPU workers use surge one. GPU
requests select surge zero and max unavailable one to fit a single card.
The model status distinguishes updated, ready and desired replicas at the
current generation. `InferenceService` uses the resource name as the model alias
and filters EndpointSlices for ready, nonterminating Pods. Pod UID fences
in-flight accounting and prefix hints across replacement. External endpoints
use model UID and generation as identity.

Routing decisions and leased capacity share one mutex per alias. Round Robin uses
eligible slots, Least Outstanding counts active requests, QueueAware estimates
outstanding input/output work per slot, and PrefixAware discounts work for
a recently successful matching prefix. The prefix score uses bounded byte-prefix
hashes and estimates affinity. The simulated worker reports its own cache hits.
Prometheus labels distinguish affinity and reported cached tokens.

The Router enforces bounded queue depth, queue deadline and upstream deadline.
Client cancellation reaches the backend HTTP context. SSE is flushed at frame
boundaries, and no request is replayed after a partial stream. Redis and
PostgreSQL remain Gateway dependencies for shared rate, accounting and
idempotency. Scaling uses recent completed TTFT and queue pressure, waits for
readiness before compounding scale-up, and requires idle time before scale-down.
Only the same-name service can control a model's replicas.

The Router control state and scaling samples are process-local. The chart runs
one router deployment with a namespaced Role. The Pod scheduler is Kubernetes.
This layer schedules requests to ready inference workers. It does not divide a
model across GPU devices.
