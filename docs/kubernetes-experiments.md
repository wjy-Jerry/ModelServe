# Kubernetes inference lab results

Measured on December 16, 2026. The lab ran on Windows with WSL2 and a single
RTX 4060 Laptop GPU with 8,188 MiB of device memory. A fresh kind v1.32.2
cluster had one control plane and two CPU worker nodes on the same host.
The Go Operator and router, FastAPI Gateways, monitors, stores and fixture
workers ran as Pods. The pinned CUDA vLLM engine ran inside WSL2 and was
reachable only through the private kind bridge.

[Architecture and upstream audit](kubernetes-design.md) ·
[Acceptance criteria](kubernetes-acceptance.md) ·
[Reproduction](kubernetes-reproduce.md) ·
[Run evidence](../evidence/kubernetes)

## Four-policy comparison with controlled SSE workers

The load generator replays 144 offers from 48 three-turn synthetic Agent
sessions with shared system prefixes, 88 short and 56 long requests, and
bursty arrivals. It injects four worker stalls at fixed positions and a
70 ms worker-side delay at fixed positions among the remaining requests.
Identical requests and delays reach every policy arm. Each trial starts
with fresh fixture Pods, across three repeats with rotated policy order.
The compressed arm multiplies every interarrival interval by 0.38.
All 3,456 offers, individual statuses, generated text and token IDs, and per-request
wire timings are archived. Fixture output and its cached token counts are
synthetic.

Each table cell is the median of three per-run measurements. Brackets show
the observed run range for Goodput. TTFT is dispatch-to-first-text. Goodput
requires scheduled-arrival-to-first-text within 300 ms and completion within
1,500 ms. Goodput, successful requests/s and synthetic tokens/s all use the
wall-clock trial duration. Tail percentiles summarize completed requests.
Rejections count HTTP 429. Router timeouts count HTTP 504. The shared client
summary's `timeout_rate` field counts local client deadlines.

| Pace | Policy | TTFT P50 / P95 / P99 ms | E2E P50 / P95 / P99 ms | TPOT P50 ms | Successful req/s | Fixture tok/s | SLO Goodput req/s | 429 / 504 | Cached prompt tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00 | Round Robin | 20 / 118 / 152 | 101 / 245 / 276 | 3.29 | 15.18 | 389 | 15.18 [15.18–15.18] | 0% / 2.8% | 9.03% |
| 1.00 | Least Outstanding | 21 / 119 / 157 | 100 / 246 / 275 | 3.30 | 15.18 | 389 | 15.18 [15.18–15.18] | 0% / 2.8% | 9.03% |
| 1.00 | QueueAware | 21 / 119 / 154 | 95 / 246 / 276 | 3.28 | 15.18 | 389 | 15.18 [15.18–15.18] | 0% / 2.8% | 9.03% |
| 1.00 | PrefixAware | 21 / 116 / 152 | 101 / 245 / 276 | 3.29 | 15.18 | 389 | 15.18 [15.18–15.18] | 0% / 2.8% | 9.03% |
| 0.38 | Round Robin | 164 / 403 / 427 | 258 / 464 / 564 | 3.26 | 18.90 | 480 | 15.64 [13.17–17.88] | 22.2% / 2.1% | 8.82% |
| 0.38 | Least Outstanding | 191 / 399 / 430 | 267 / 500 / 581 | 3.29 | 18.20 | 484 | 14.60 [11.00–18.38] | 24.3% / 2.1% | 8.92% |
| 0.38 | QueueAware | 166 / 404 / 428 | 262 / 527 / 582 | 3.27 | 17.57 | 430 | 13.05 [11.95–26.28] | 27.8% / 2.1% | 8.50% |
| 0.38 | PrefixAware | 179 / 391 / 426 | 290 / 491 / 549 | 3.29 | 17.31 | 479 | 14.04 [13.40–14.79] | 29.9% / 2.1% | 8.17% |

At original pace all four policies completed 140 of 144 offers per trial and
met SLO on every completion. Under compressed arrivals, Round Robin had the
highest median SLO Goodput. QueueAware reached 26.28 SLO req/s in one run and
11.95 in another. Its median long-cohort SLO pass rate was 48.2%, versus 64.3%
for Round Robin. PrefixAware had the lowest compressed P95 TTFT, with a 50.0%
short-cohort SLO pass rate versus 59.1% for Round Robin. The simplified cache
did not show a hit-rate advantage for affinity. Round Robin remains the
default. Additional repetitions and independent GPU workers would be needed
to estimate the benefit of engine-level KV-aware routing.

## Real CUDA path

Three sequential 16-token requests generated real output through the existing
FastAPI Gateway, the Go Router, and vLLM 0.10.2 with a 256 MiB allocated KV pool.
The worker used Torch 2.8.0+cu128 and the pinned Qwen2.5-0.5B-Instruct weights.
Median client TTFT was **40.44 ms** (29.48–152.35 ms), median TPOT
**9.83 ms** (9.06–22.39 ms), and median completion latency **188.00 ms**
(165.79–488.71 ms). All three streams ended in `[DONE]` with 16 reported and
observed singleton token events. Peak sampled device-wide memory was
**1,514 MiB** and peak sampled device utilization was **58%** across 39
observations at 250 ms resolution. These are three functional verification requests using one
worker. The true engine performance sweeps are in the existing
[inference optimization report](v03-performance.md).

## Lifecycle, failures and recovery

| Injected event | Measured outcome |
| --- | --- |
| ModelDeployment template update | Three replacement Pods became ready across both CPU worker nodes. Ready counts excluded terminating endpoints. |
| Forced fixture Pod kill | Replacement ready in **2.99 s**. Probe sequence included **200 → 502 → 200**. |
| Worker timeout | Observed **504**, followed by a successful request. |
| Client closes SSE after first frame | A subsequent request completed with bounded worker capacity. The Go integration test independently checks upstream context cancellation. |
| Autoscaling under sustained pressure | Fixture replica count reached **1 → 3 → 1**. Shrink completed **27.53 s** after pressure ended in the first run and **25.37 s** on the independent NodePort run, which returned 84 successes and 188 bounded-queue rejections during load. |
| PostgreSQL StatefulSet stopped | Gateway live **200**, ready **503**, inference **503**. After restart, readiness and durable idempotent replay recovered in **1.94 s**. |
| Redis StatefulSet stopped | Gateway live **200**, ready **503**, inference **503**. Restart and durable replay recovered in **2.93 s**. |
| Network latency | 5/5 HTTP 200 on each path. Moving the first response through a 70 ms TCP relay increased median first byte from **3.16 ms** to **74.41 ms**. The WSL kernel rejected the separate `tc netem` attempt. |

Store recovery starts when the test restores the replica and ends once a
previous response has been replayed. Redis and PostgreSQL each had one
instance and local persistence. The controlled TCP relay delayed the
outside-client response leg. It did not impose loss or jitter inside an
inter-Pod connection.

Early workflow runs exposed two test harness issues. The rollout assertion
counted a terminating Ready Pod. The port-forwarded overload client also
timed out after the other lifecycle checks passed. The replacement CI test
uses an ephemeral kind NodePort Service. The same path passed on the local
cluster. [Workflow failure record](../evidence/kubernetes/ci-port-forward-failure.txt) ·
[Local NodePort retest](../evidence/kubernetes/kind-e2e-nodeport.json)

## Monitoring and operating boundaries

Prometheus discovered two Gateway Pods, the Router and two fixture Pods,
and scraped the external CUDA vLLM target. Grafana served the provisioned
dashboard and returned a live vLLM metric through its Prometheus data source.
A supplied W3C trace ID connected FastAPI, Go Router
admission and scheduling, and the controlled Worker. A separate real CUDA
replay used vLLM's OTLP HTTP exporter. The same trace ID linked FastAPI,
Go admission and scheduling, and the vLLM `llm_request` span. It recorded
34 input and 8 output tokens, 0.13 ms engine queue time, 122.47 ms
prefill, and 333.91 ms decode for that request. The export uses the engine's
`unknown_service:python` resource name. These vLLM request-phase measurements
come from the separately instrumented trace. The existing
[GPU profiling report](v03-performance.md) covers kernel timing.
[CUDA trace](../evidence/kubernetes/trace-cuda-export.log) ·
[Raw stream](../evidence/kubernetes/traced-cuda.sse.gz)

The managed GPU example requires a device plugin and model PVC and is provided
as a manifest. The measured CUDA path uses a probed WSL2 endpoint. This lab
does not establish GPU-in-Pod compatibility, multi-GPU scheduling, router
HA, shared KV cache state, or replicated PostgreSQL.
