# ModelServe

ModelServe is a single-host LLM inference gateway and GPU benchmarking project. It serves Qwen locally through llama.cpp, exposes an OpenAI-compatible chat endpoint, and records a Transformers CUDA baseline with serial and fixed-batch generation.

```mermaid
flowchart LR
    A[CLI · SDK · Agent apps] -->|Chat Completions / SSE| G[FastAPI gateway]
    G --> Q[Bounded per-model FIFO]
    G --> S[(SQLite WAL: limits, quota, replay)]
    Q --> R[Endpoint routing and circuit breakers]
    R --> E[llama.cpp CUDA server]
    E --> GPU[RTX 4060 Laptop GPU]
    L[GPU load generator] --> G
    L --> E
    G --> P[Prometheus / Grafana]
    E --> P
    G -. Optional OTLP spans .-> O[Local OTLP collector]
```

## Quick start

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

To call the gateway from an OpenAI-compatible client, set the base URL to `http://127.0.0.1:8000/v1` and model to `qwen-local`. `MODELSERVE_KEYS_JSON` accepts a JSON object of tenant names and distinct bearer tokens. An empty object enables a single local tenant. The default bind address is loopback. Trusted clients can send `Idempotency-Key` on non-streaming completions for completed-result replay. Stream terminal events use `[DONE]`. For errors occurring after headers, examine the SSE error event.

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

For the Compose stack, bind llama-server to an interface reachable from Docker, with `--metrics` enabled. Set `GRAFANA_ADMIN_PASSWORD` and run `docker compose up --build`. Grafana is on port 3000 and Prometheus on port 9090. The provisioned dashboard uses live gateway counters and histograms. The inference process runs independently on the host.

## Benchmarks and integrations

- [GPU report](docs/experiments.md), [raw experiments](evidence/gpu/), [market and source review](docs/research.md) and [integration notes](docs/integrations.md).
- [Bilingual résumé bullets](docs/resume.zh-en.md) and [80 source and GPU interview questions](docs/interviews.zh-CN.md).
- Gateway CPU tests use simulated upstream responses for fault injection. GPU metrics come from separate runs against actual CUDA inference.
- Run `scripts/gpu_suite.ps1` with a fresh engine log that confirms CUDA offload. `python -m scripts.transformers_baseline --help` documents the standalone CUDA baseline. The load generator embeds complete request observations and NVIDIA GPU sensor samples in JSON.

## Scope

This release covers text chat, one process per gateway, per-model admission and per-endpoint failover. It relies on upstream token usage for exact accounting. If a stream ends early, the reserved output budget is retained. Requests use a UTC-day output allowance, and replay bodies stay in SQLite until expiry or deletion. An expired in-flight key can be used again. Recovery is bounded by the configured replay TTL. Endpoint retries happen before response content is sent, so a failed upstream attempt can still consume computation. Keep the gateway on loopback or put authentication, TLS and request body limits at a trusted ingress.

Third-party runtimes provide the tokenizer, kernels and backend scheduling. The repository ships no model weights or third-party runtime binaries. See [NOTICE](NOTICE.md) for source and weight licenses.
