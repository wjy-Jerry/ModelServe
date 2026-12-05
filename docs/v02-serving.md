# v0.2 design and failure semantics

```mermaid
flowchart LR
    A[SDK / AgentForge / AgentGuard / LangGraph] --> N[Nginx]
    N --> G1[Gateway A]
    N --> G2[Gateway B]
    G1 --> R[(Redis rate windows and GPU leases)]
    G2 --> R
    G1 --> P[(PostgreSQL registry, reservations and replay)]
    G2 --> P
    G1 --> E[OpenAI-compatible inference engine]
    G2 --> E
    E --> GPU[One RTX 4060 Laptop GPU]
    G1 --> M[Prometheus / Grafana]
    G2 --> M
    E --> M
    G1 -. Request and state spans .-> O[Local OTLP receiver]
    G2 -. Request and state spans .-> O
```

Gateway instances are interchangeable at the API boundary. They each run a bounded local FIFO. Redis has the shared engine capacity, so starting a second gateway does not double the number of model admissions. A Lua command removes expired leases and grants a unique token atomically. Each token is released by its owner and has a TTL for process death. The local FIFO orders each instance. Shared lease acquisition polls and therefore has no global FIFO ordering guarantee. Both queue stages use the gateway queue deadline.

Redis also owns request-rate counters and uses its own clock for UTC-minute windows. A fresh attempt consumes a rate allowance even if the subsequent PostgreSQL reservation is rejected. Replay lookup precedes the rate operation so completed results can be recovered during transient Redis disruption. An unknown request fails closed when either shared store is unavailable.

PostgreSQL holds the model registry, tenant-day counters, requests, and idempotency keys. PostgreSQL transactions serialize each key, insert the request and reserve output budget before inference. A conditional upsert constrains quota under concurrent requests. Settlement matches the unique request identity and pending status before adjusting usage. Replay stores a body only for keyed requests. Reservation and realized billing share a single tenant-day counter. Gateway restarts preserve results and reservations through PostgreSQL's volume.

An in-flight retry returns 409. Successful replays return the original body. A replica dying after admission leaves a conservative reservation and an uncertain request. The sweeper records that uncertainty and prevents automatic reuse of the key within the retention window. Application-level idempotency cannot prove the backend executed exactly once. An abandoned attempt can execute without returning a response. The retention design intentionally prefers accounting conservatism over undercharging or immediate duplicate generation.

Registry definitions seed the PostgreSQL catalog on startup, and each replica rejects a conflicting definition. Treat changes as a coordinated migration or add a new alias. Redis and PostgreSQL each have a single local instance and their failure modes remain distinct. Redis AOF mitigates restart loss for its minute window. Aligned deployment settings and Postgres remain necessary for enforcing quotas consistently. Neither database is configured for replication in this lab.

Nginx round-robins both gateways and stops selecting an endpoint that repeatedly fails to connect. It does not enable retries for already-sent non-idempotent requests. Gateway health distinguishes the process from dependency readiness, and the upstream circuit breaker remains per process. The chart and trace fixtures expose separate request, queue, and model timing boundaries.

## Reproduce

Serve the pinned checkpoint with `scripts/vllm_wsl.sh` or route the shared gateway to the host inference engine in `config/distributed.json`. When using Compose with a WSL host engine, bind the engine to the host interface reachable from the Compose bridge and set `MODELSERVE_ENGINE_HOST_IP` if the default host gateway differs. Provision a fresh PostgreSQL volume when testing with different catalog definitions.

Set `MODELSERVE_DB_PASSWORD` to an alphanumeric or hex test password, `MODELSERVE_DISTRIBUTED_KEYS_JSON` to a JSON object of synthetic tenants and unique bearer tokens, and `GRAFANA_ADMIN_PASSWORD` before running:

```bash
docker compose -f compose.distributed.yaml up --build
```

Check the route at `http://127.0.0.1:18080/readyz`, scrape Prometheus at port 19090, and open Grafana on port 13000. Enable the optional `tracing` profile with `MODELSERVE_OTLP=1` for the collector, or point `MODELSERVE_OTLP_ENDPOINT` at the local OTLP probe. Use published gateway ports on an isolated lab override when running `scripts.distributed_demo` directly against both replicas. [Raw experiment evidence](../evidence/v02/distributed/)

## Engineering verification boundaries

The real vLLM run routed six requests through Nginx in alternating replica order. Eight attempts sharing one idempotency key produced one generation and seven 409 responses. The rate test accepted 60 of 64 requests across both replicas. The quota race started 8 output tokens below the test tenant's limit, accepted one 8-token reservation and rejected the other. The 40-request pressure test completed 12, rejected 8 with 503 and expired 20 queue waits with 504. These outcomes reflect the local arrival burst, deadlines and model configuration.

After gateway A was stopped, four consecutive real inference calls completed through B. Earlier trials during DNS convergence or while switching engine processes produced transient 504 or 503 responses, so the test establishes recovery and makes no zero-error failover claim. Redis outage failed closed for new work. Restarting PostgreSQL and both gateways preserved the registry, reservations and replayed result. Two OTLP traces correlated the HTTP server span, the shared reservation, Redis admission, PostgreSQL settlement and the upstream HTTP request.

AgentForge strict mode, AgentGuard allowed/denied tool invocation and audit, and the existing LangGraph workflow were rerun through the same Nginx endpoint. [Integration outputs](../evidence/v02/integrations/)

- **CPU containers:** Two gateways, Redis, PostgreSQL, Nginx and Prometheus were run through Compose. Grafana was run as a Windows-native process against the real container Prometheus. A Grafana Linux image download attempt timed out. [Dashboard screenshot and API evidence](../evidence/v02/distributed/)
- **Native GPU:** The shared gateway routed to vLLM 0.10.2 in WSL2. The timed benchmark connects directly to the native WSL process and separately to Windows llama.cpp and Transformers.
- **GPU container:** An independent Ubuntu container used bind-mounted WSL driver libraries and CUDA runtime with `/dev/dxg`. llama.cpp logged 25/25 layers offloaded and returned a real SSE completion. This is a device-passthrough smoke test, with no GPU container throughput claim. `scripts/wsl_gpu_container.sh` reproduces it with an extracted b13004 Linux CUDA distribution and F16 weights. [GPU-container evidence](../evidence/v02/container/)

All three paths share one physical RTX. The stock SQLite path remains supported without distributed dependencies.
