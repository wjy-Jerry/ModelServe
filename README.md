# ModelServe

ModelServe serves Qwen2.5-0.5B-Instruct through vLLM on WSL2 and measures inference on one RTX 4060 Laptop GPU. Two FastAPI gateway instances share one engine. Redis owns rate limits and admission leases. PostgreSQL holds model registrations, quota reservations, usage and idempotency records. [v0.2.0-rc.1](https://github.com/wjy-Jerry/ModelServe/releases/tag/v0.2.0-rc.1)

The inference performance experiment replays a fixed burst of 144 Agent requests.
Prefix caching raised median throughput from **186 to 287 output tokens/s** and
reduced P95 arrival-to-first-text from **12.42 to 5.83 s**. The 64 MiB KV pool
saved **204 MiB** of sampled peak device memory and triggered **60 preemptions per
trial**. The branch also verifies FIFO cancellation handoff and real shared-state
recovery. [Experiment results](docs/v03-performance.md) ·
[vLLM source analysis](docs/v03-scheduler.md) · [Reproduction](docs/v03-reproduce.md).

The Kubernetes lab adds a Go/Kubebuilder Operator, `ModelDeployment` and
`InferenceService` CRDs, a Helm chart, readiness-aware SSE routing, bounded
queues, and TTFT/queue-driven scaling. On kind, a forced fixture Pod kill
recovered in **2.99 s** and scaling moved **1 → 3 → 1**. The four-policy
matrix uses controlled SSE workers, and Round Robin remains the default.
A separate GPU run verified streams through both the existing Gateway and
the Go Router to one WSL2 CUDA vLLM worker. [Kubernetes results and methods](docs/kubernetes-experiments.md) ·
[Architecture](docs/kubernetes-design.md) · [Run the lab](docs/kubernetes-reproduce.md).

| v0.2 experiment | Measured result |
|---|---|
| WSL2 vLLM 0.10.2 CUDA | **382 output tokens/s** at four clients and **4.29 SLO-qualified requests/s** on the fixed-arrival mixed workload. |
| vLLM KV sizing | An explicit 256 MiB KV pool cut sampled peak VRAM **4,763 → 1,447 MiB** with **382 → 385 output tok/s** in the four-client repeats. |
| Same-checkpoint mixed load at 5 arrivals/s | Windows llama.cpp F16 delivered **4.89 SLO-qualified requests/s** and the serial Transformers FP16 HTTP baseline delivered **0.06**. SLO thresholds were 300 ms TTFT and 1,500 ms end to end. |
| CUDA profiler and cache | PyTorch captured **6,929 CUDA events**. The observed cache storage matched **12,288 bytes/token**. Prefill grew from 26.55 ms at 128 tokens to 220.45 ms at 1,536. |
| Standalone Triton RMSNorm | For 128 × 896 FP16 inputs, median time was **13.07 µs** with Triton and **60.87 µs** with eager PyTorch. All four tested shapes passed the numerical check. |
| Frozen quality checks | F16 **13/60**, derived Q8_0 **12/60**, derived Q4_K_M **9/60**. Full responses and format failures are published. |
| Shared serving and recovery | Eight attempts with one key produced one generation and seven 409 responses. A 40-request burst completed **12** requests, rejected **8** with 503 and timed out **20** with 504. Gateway failover and durable replay after a PostgreSQL restart were verified. |

![Measured output throughput and SLO goodput across llama.cpp, Transformers and WSL2 vLLM](evidence/v02/benchmark/comparison.png)

Bars show the median of three repeats and error bars show the measured range. The engine comparison includes Windows and WSL2 execution environments. The Triton result is a kernel microbenchmark outside the serving path. [Performance and GPU profiling](docs/v02-performance.md) · [Fault experiment evidence](evidence/v02/distributed/)

## Architecture

```mermaid
flowchart LR
    A[CLI · SDK · Agent apps] -->|Chat Completions / SSE| N[Nginx]
    N --> GA[FastAPI gateway A]
    N --> GB[FastAPI gateway B]
    GA & GB --> R[(Redis: rate and slot leases)]
    GA & GB --> S[(PostgreSQL: registry, quotas and replay)]
    GA & GB --> E[vLLM on WSL2 or an OpenAI-compatible engine]
    E --> GPU[One RTX 4060 Laptop GPU]
    B[Benchmark client] --> E
    GA & GB & E --> P[Prometheus / Grafana]
```

## Quick start

### WSL2 vLLM and two gateway instances

Use WSL2 with NVIDIA CUDA passthrough, Python 3.12, uv, Docker Compose and OpenSSL. Download the pinned Qwen weights to a local directory and replace the sample path below. The launcher runs offline after the snapshot is available. [Qwen2.5-0.5B-Instruct snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

In the first WSL terminal, start the GPU engine with the verified 256 MiB KV pool. The address must be reachable from the Docker bridge.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'vllm==0.10.2' 'transformers==4.57.6'
export MODELSERVE_ENGINE_BIND="$(hostname -I | awk '{print $1}')"
bash scripts/vllm_wsl.sh /absolute/path/to/qwen --kv-cache-memory-bytes 268435456
```

In a second WSL terminal, generate credentials for a fresh stack and start the two gateways and their shared services. Reuse the PostgreSQL password when restarting an existing database volume.

```bash
export MODELSERVE_ENGINE_HOST_IP="$(hostname -I | awk '{print $1}')"
export MODELSERVE_DB_PASSWORD="$(openssl rand -hex 24)"
export GRAFANA_ADMIN_PASSWORD="$(openssl rand -hex 24)"
export MODELSERVE_API_KEY="$(openssl rand -hex 24)"
export MODELSERVE_DISTRIBUTED_KEYS_JSON="$(printf '{"demo":"%s"}' "$MODELSERVE_API_KEY")"
docker compose -f compose.distributed.yaml up -d --build gateway-a gateway-b proxy prometheus
```

Once ready, use the OpenAI-compatible base URL `http://127.0.0.1:18080/v1`, the `qwen-local` model alias and the demo bearer token.

```bash
curl --fail http://127.0.0.1:18080/readyz
curl --fail --no-buffer http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $MODELSERVE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-local","messages":[{"role":"user","content":"What is KV caching?"}],"stream":true,"max_tokens":32}'
```

### Standalone Windows fallback with llama.cpp

Install Python 3.11 or newer, a working NVIDIA driver, and the CUDA 12.4 Windows build plus runtime from [llama.cpp b13004](https://github.com/ggml-org/llama.cpp/releases/tag/b13004). Extract both ZIPs into the same directory. Download the default Q4_K_M file from the [pinned Qwen 0.5B GGUF revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). Update the registry revision in your gateway config when switching weights.

```powershell
python -m pip install -e ".[test]"
./scripts/engine.ps1 -Server C:/llama/llama-server.exe -Weights C:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

In a separate shell:

```powershell
modelserve serve
```

```powershell
modelserve chat "Explain KV caching in one sentence." --max-tokens 32 --stream
Invoke-RestMethod http://127.0.0.1:8000/readyz
python -m pytest -q
```

The standalone API uses `http://127.0.0.1:8000/v1` and the same `qwen-local` alias. With the local configuration it stores quota and replay state in SQLite. `MODELSERVE_KEYS_JSON` maps tenant names to distinct bearer tokens. An empty object enables a single local tenant.

The Python SDK works without the OpenAI SDK:

```python
from modelserve.sdk import ModelServe

with ModelServe() as client:
    for event in client.stream("qwen-local", [{"role": "user", "content": "Explain TTFT."}],
                               max_tokens=32):
        for choice in event.get("choices", []):
            print(choice["delta"].get("content", ""), end="")
```

## Observability

`/healthz` monitors the gateway process. `/readyz` probes configured upstream health paths. `/metrics` exposes gateway queue and admitted latency, first-content latency, outcomes, live admissions and token usage. `x-request-id` and JSON logs correlate individual requests. With the `trace` extra, set `MODELSERVE_OTLP=1` and `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces` for HTTP server and upstream client spans.

In the two-gateway deployment, Prometheus is available at `http://127.0.0.1:19090`. The Compose Grafana service uses port 13000 and loads the included dashboard. The published dashboard was verified with Windows-native Grafana reading containerized Prometheus after the Grafana Linux image download timed out. The shared-state traces came from live requests through the two gateways. [Grafana screenshot](evidence/v02/distributed/grafana-live.png) · [OTLP trace evidence](evidence/v02/distributed/otlp-live.json)

## Reports and career materials

- [Performance report and reproduction](docs/v02-performance.md) · [Raw GPU measurements](evidence/v02/benchmark/) · [Profiler and Triton records](evidence/v02/profile/) · [60-case quality evaluation](docs/v02-quality.md)
- [Shared-state design and failure semantics](docs/v02-serving.md) · [AgentForge, AgentGuard and LangGraph integration outputs](evidence/v02/integrations/)
- [v0.2 bilingual résumé and source-linked interview questions](docs/v02-career.zh-en.md) · [v0.1 release](https://github.com/wjy-Jerry/ModelServe/releases/tag/v0.1.0-rc.1) · [v0.1 GPU report](docs/experiments.md) · [v0.1 interview archive](docs/interviews.zh-CN.md)

GitHub Actions separates CPU gateway contract tests from Redis/PostgreSQL consistency tests. The GPU numbers and traces come from separate on-device runs.

## Scope

- **Deployment.** The measured multi-instance deployment has two gateways on one host sharing one physical GPU and one native vLLM process. The GPU container experiment is a separate CUDA passthrough and streaming smoke test.
- **Kubernetes.** The local kind cluster uses simulated inference workers for multi-instance comparisons and one probed WSL2 CUDA worker for real generation. Router state is process-local. The managed GPU Pod manifest requires a device plugin and a model PVC.
- **State and outages.** Redis and PostgreSQL each run as a single instance without high-availability replication or automatic promotion. Replica failover and durable replay after restart were tested. New requests fail closed when shared state is unavailable.
- **API and accounting.** Text chat supports SSE. Completed non-streaming calls can replay with an `Idempotency-Key`. Output quota resets on UTC day boundaries. Usage settlement depends on the upstream report. A request that ends without usage can retain its reserved budget.
- **Engine coverage.** The v0.2 SGLang 0.5.4 dependency blocked runtime verification. A later standalone WSL2 experiment ran SGLang 0.5.5. The Kubernetes CUDA test uses vLLM 0.10.2. [Engine experiments](docs/v03-performance.md)

Third-party runtimes provide the tokenizer, kernels and backend scheduling. The repository ships no model weights or third-party runtime binaries. See [NOTICE](NOTICE.md) for source and weight licenses.
