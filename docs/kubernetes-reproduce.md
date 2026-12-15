# Reproduce the Kubernetes lab

Use Go 1.24, Python 3.11+, Helm 3, Docker, kind 0.27 and kubectl. The local lab
uses a kind v1.32.2 control plane and two CPU worker nodes on one WSL2 host.
The Go service runs a namespace-scoped controller and router. The Gateway is
the existing Python service. The only real GPU worker runs vLLM on WSL2.

## Build and verify the API

```bash
cd kube
go install sigs.k8s.io/controller-tools/cmd/controller-gen@v0.17.3
go install sigs.k8s.io/controller-runtime/tools/setup-envtest@v0.0.0-20261123162629-ad0c7bcc3310
export KUBEBUILDER_ASSETS="$(setup-envtest use 1.32.x -p path)"
controller-gen object paths=./api/...
controller-gen crd paths=./api/... output:crd:dir=helm/modelserve/crds
go test -race ./...
cd ..
python -m pip install -e '.[test]'
python -m pytest -q
helm lint kube/helm/modelserve --set demo.enabled=true --set monitoring.enabled=true
```

## Real kind lifecycle and simulated routing

Create a dedicated cluster. If testing cross-node Pod placement, use one
control-plane and two worker entries in your kind configuration.

```bash
kind create cluster --name modelserve-kube --image kindest/node:v1.32.2 \
  --kubeconfig "$PWD/runtime-kubeconfig" --wait 120s
export KUBECONFIG="$PWD/runtime-kubeconfig"
docker build -t modelserve-kube:dev kube
bash kube/scripts/deploy-kind.sh
bash kube/scripts/fixture-matrix.sh "$PWD/runtime/kube-matrix"
KUBE_PACE=0.38 bash kube/scripts/fixture-matrix.sh "$PWD/runtime/kube-compressed"
```

The matrix rolls the fixture Deployment between trials to clear worker memory
and router affinity. Four policies run three repeats, with policy order rotated.
The fixture makes no LLM calls. It injects scheduled worker stalls and controlled
delay sample IDs while preserving the same workload and generation budget. Its
response includes simulated cached prompt tokens and singleton Token events.
The arrival-scale option changes only the arrival intervals.

```bash
kubectl -n modelserve port-forward svc/modelserve-router 18180:8080
# In a separate terminal
python kube/scripts/kind-e2e.py --out runtime/kube-e2e
# Linux kind host with tc and kernel netem support
bash kube/scripts/netem-e2e.sh
```

The lifecycle test changes a ModelDeployment, observes new ReplicaSets, kills
a dedicated fixture Pod and checks recovery, tests timeout/cancellation, then
exercises scale-up and scale-down. The netem command touches only a fixture
Pod's network namespace and removes its own qdisc.

If the host kernel lacks the `netem` qdisc, keep the router port-forward open
and compare fresh connections through two loopback TCP relays. This injects
latency on the response leg before its first bytes reach the client.

```bash
python kube/scripts/bridge-vllm.py --bridge-ip 127.0.0.1 --engine-port 18180 --port 18185 &
baseline=$!
python kube/scripts/bridge-vllm.py --bridge-ip 127.0.0.1 --engine-port 18180 --port 18186 --delay-ms 70 &
impaired=$!
trap 'kill "$baseline" "$impaired"' EXIT
for i in {1..5}; do
  for port in 18185 18186; do
    curl --fail --silent --output /dev/null --write-out "$port %{time_total}\n" \
      "http://127.0.0.1:$port/health/fixture"
  done
done
```

## Real CUDA and Gateway

Prepare the pinned Qwen2.5 checkpoint and execute
`bash scripts/vllm_wsl.sh /path/to/qwen --kv-cache-memory-bytes 268435456`
in the vLLM 0.10.2 environment. Keep it loopback-only. On the WSL host, find
the IPv4 gateway of the dedicated kind bridge with `docker network inspect kind`,
then run
`python kube/scripts/bridge-vllm.py --bridge-ip <kind-bridge-ip>`.
Use [external-vllm.yaml](../kube/examples/external-vllm.yaml) with the bridge
address. The managed [GPU example](../kube/examples/vllm-gpu.yaml) illustrates
the NVIDIA device plugin and read-only PVC path on a suitably provisioned cluster.

```bash
docker build --network=host -t modelserve-gateway:dev -f Dockerfile.distributed .
kind load docker-image modelserve-gateway:dev --name modelserve-kube
for image in postgres:16.11-alpine public.ecr.aws/docker/library/redis:7.4.5-alpine \
             prom/prometheus:v3.5.1 grafana/grafana:12.1.1 otel/opentelemetry-collector:0.140.0; do
  docker pull "$image"
  kind load docker-image "$image" --name modelserve-kube
done
export NAMESPACE=modelserve-gpu
bash kube/scripts/lab-state.sh
# Set the externalURL field in the example to your private bridge address.
```

For the initial install apply the CRs after Helm has installed the CRDs.
The existing Gateway state secret supplies Redis/PostgreSQL connection strings.
The demo includes fixture workers for tracing beside the external CUDA worker.

```bash
helm upgrade --install gpulab kube/helm/modelserve -n "$NAMESPACE" \
  --set demo.enabled=true --set gateway.enabled=true --set gateway.replicas=2 \
  --set gateway.existingStateSecret=modelserve-state --set monitoring.enabled=true \
  --set gateway.models.qwen.revision=qwen-vllm-cuda \
  --set gateway.models.qwen.concurrency=4 --set gateway.models.qwen.queue=12 \
  --set gateway.models.qwen.maxOutput=64
kubectl -n "$NAMESPACE" apply -f kube/examples/external-vllm.yaml
kubectl -n "$NAMESPACE" wait --for=condition=Ready inferenceservice/qwen --timeout=120s
kubectl -n "$NAMESPACE" port-forward service/gpulab-gateway 18181:8000
# In a separate terminal
python kube/scripts/gpu-state-e2e.py --out runtime/kube-gpu
```

The optional chart monitoring services expose Prometheus on 9090, Grafana on
3000 and OTLP HTTP on 4318. Port-forward to localhost before using the dashboard.
Grafana's lab-only anonymous Viewer is intended for this local ClusterIP service.
Set `monitoring.extraScrapeTargets` to include the external CUDA /metrics
address when needed. Existing shared-store secrets and the optional Gateway key
secret remain Kubernetes-managed.

For an independently instrumented CUDA run, forward the Collector's OTLP
HTTP port and start a traced vLLM process on a second loopback port. Replace
the existing TCP relay with one pointing at engine port 18093. Keep the
Gateway port-forward open.

```bash
# Collector port-forward terminal
kubectl -n modelserve-gpu port-forward svc/gpulab-otel 18188:4318

# vLLM environment terminal with the OTLP HTTP exporter installed
export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
bash scripts/vllm_wsl.sh /path/to/qwen --port 18093 --kv-cache-memory-bytes 268435456 \
  --otlp-traces-endpoint http://127.0.0.1:18188/v1/traces --collect-detailed-traces all

# TCP relay terminal
python kube/scripts/bridge-vllm.py --bridge-ip <kind-bridge-ip> --engine-port 18093

# Client terminal
trace=$(openssl rand -hex 16)
curl --fail --no-buffer http://127.0.0.1:18181/v1/chat/completions \
  -H "traceparent: 00-$trace-51ef05a177fc4678-01" -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Name a primary color."}],"max_tokens":8,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true}'
# Wait for the exporters to flush, then collect the matching spans.
kubectl -n modelserve-gpu logs deploy/gpulab-otel | grep -F -B 6 -A 25 "$trace"
```
