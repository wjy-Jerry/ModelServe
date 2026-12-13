# Reproduce the inference experiments

The branch assumes one local CUDA device and a WSL2 Ubuntu 24.04 shell. The tested
runtime used Windows driver 572.83 and CUDA 12.8. Install separate environments for
the engine and any comparator. Use a predownloaded Qwen2.5-0.5B-Instruct checkpoint
from revision `7ae557604adf67be50417f59c2c2f167def9a775`. The matrix verifies the
original Safetensors SHA-256 before opening the checkpoint. Warm-up and requests
remain on loopback. Run one GPU experiment at a time.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'vllm==0.10.2' 'transformers==4.57.6'
python -m pip install -e '.[test,distributed]'
bash scripts/agent_matrix.sh /path/to/qwen runtime/agent-performance
# Run just one arm with the same protocol
bash scripts/agent_matrix.sh /path/to/qwen runtime/agent-performance prefix-on
```

The harness starts a fresh vLLM process for each arm. Every measured repeat
replays 144 requests with the same IDs, prompts, intended first identifier,
generation budgets and arrival schedule. Workload construction uses prerecorded
assistant/tool turns to isolate the offered load from earlier generated text.
Three repeated trials run under each engine condition. Arms run sequentially
in the order shown by the script. Prefix-enabled arms reset before their fixed
warm-up, so matches are attributable to the same warm-up and scored replay.
The prefix reset endpoint is enabled only on the loopback lab listener.
Run the GPU lab on an idle host. Raw output length must equal its declared
budget. Use a 300 ms arrival-to-first-visible-text and 1,500 ms arrival-to-finish
SLO. Token-derived TPOT requires every emitted token ID to be observed.

```bash
python -m scripts.summarize_agent_runs --baseline runtime/agent-performance/baseline.json \
  --out runtime/agent-performance/summary.json runtime/agent-performance/baseline.json \
  runtime/agent-performance/prefix-on.json runtime/agent-performance/budget-128.json \
  runtime/agent-performance/budget-1536.json runtime/agent-performance/budget-3072.json \
  runtime/agent-performance/chunk-off.json runtime/agent-performance/kv-64.json \
  runtime/agent-performance/kv-40.json runtime/agent-performance/dispatch-{fifo,shortest}.json \
  runtime/agent-performance/graphs.json runtime/agent-performance/prefix-graphs.json \
  runtime/agent-performance/seqs-8.json
```

Include completed arms only in the aggregation command. The SGLang arm uses a
separate WSL environment with SGLang 0.5.5 and its declared Transformers 4.57.1,
plus PyTorch 2.8.0. Its own memory fraction and kernels differ from vLLM.

```bash
python3.12 -m venv runtime/sglang-venv
source runtime/sglang-venv/bin/activate
python -m pip install 'sglang==0.5.5'
python -m pip install -e .
export CUDA_HOME="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cuda_runtime"
# If libnuma.so.1 is absent, add the Ubuntu libnuma1 library in the lab directory.
mkdir -p runtime/sglang-system
(cd runtime/sglang-system && apt-get download libnuma1 && dpkg-deb -x libnuma1_*.deb .)
export LD_LIBRARY_PATH="$PWD/runtime/sglang-system/usr/lib/x86_64-linux-gnu:/usr/lib/wsl/lib"
bash scripts/sglang_agent.sh /path/to/qwen runtime/agent-performance
```

## CUDA profiling and operator tests

Triton may require a C compiler and the matching Python headers. In the lab
those headers were extracted into a temporary directory and exposed through
`C_INCLUDE_PATH`. Run the next two sections separately from the engine matrix.

```bash
python -m scripts.fused_residual_norm --out runtime/agent-performance/fused-norm.json
python -m pip install matplotlib
python -m scripts.plot_agent_runs --summary runtime/agent-performance/summary.json \
  --out runtime/agent-performance/agent-performance.png

# Terminal 1
export VLLM_TORCH_PROFILER_DIR="$PWD/runtime/agent-performance/traces"
export VLLM_TORCH_PROFILER_WITH_STACK=0
export VLLM_CUSTOM_SCOPES_FOR_PROFILING=1
bash scripts/vllm_wsl.sh /path/to/qwen --max-num-batched-tokens 3072 --kv-cache-memory-bytes 268435456
# Terminal 2
python -m scripts.profile_vllm_trace \
  --workload runtime/agent-performance/workload.json \
  --traces runtime/agent-performance/traces \
  --out runtime/agent-performance/profile-report.json
```

## Resource fault testing

Use a dedicated Redis and PostgreSQL whose processes may be stopped. The following
reproduction gives each service a loopback-only port. The measured experiment
used Redis 7.0.15 and PostgreSQL 16.16 from the Ubuntu packages.

```bash
docker run -d --name ms-lab-redis -p 127.0.0.1:16385:6379 redis:7-alpine
docker run -d --name ms-lab-pg -p 127.0.0.1:15465:5432 \
  -e POSTGRES_USER=modelserve -e POSTGRES_PASSWORD=local-lab postgres:16-alpine
mkdir -p runtime/controls
for pair in 'redis ms-lab-redis' 'postgres ms-lab-pg'; do
  read -r service name <<< "$pair"
  printf '#!/usr/bin/env bash\nexec docker "$1" %s\n' "$name" > "runtime/controls/$service"
done
chmod u+x runtime/controls/*
export MODELSERVE_TEST_POSTGRES_URL=postgresql://modelserve:local-lab@127.0.0.1:15465/postgres
export MODELSERVE_TEST_REDIS_URL=redis://127.0.0.1:16385/0
python -m pytest -q
python -m scripts.resource_faults --postgres "$MODELSERVE_TEST_POSTGRES_URL" \
  --redis "$MODELSERVE_TEST_REDIS_URL" --redis-control "$PWD/runtime/controls/redis" \
  --postgres-control "$PWD/runtime/controls/postgres" --out runtime/resource-faults
```

The lab uses loopback listeners, a fresh account namespace, and a controlled SSE
fixture upstream. It exercises request cancellation, full local queues, finite
waiting time, Redis and PostgreSQL outages, a forced gateway exit and lease
recovery. Service recovery tests do not contribute to the GPU benchmark.
