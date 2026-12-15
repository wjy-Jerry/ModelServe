#!/usr/bin/env bash
set -euo pipefail
: "${KUBECONFIG:?Use the dedicated kind kubeconfig}"
namespace=${NAMESPACE:-modelserve}
release=${RELEASE:-modelserve}
out=${1:-runtime/kube-matrix}
cd "$(dirname "$0")/../.."
mkdir -p "$out"
context=$(kubectl config current-context)
[[ $context == kind-* ]] || { echo "Use a disposable kind cluster"; exit 1; }
k() { kubectl -n "$namespace" "$@"; }
k port-forward "svc/$release-router" 18180:8080 > "$out/forward.log" 2>&1 &
forward=$!
trap 'kill "$forward" 2>/dev/null || true' EXIT
for ((i=0;i<20;i++)); do
  if curl --noproxy '*' -fsS http://127.0.0.1:18180/live >/dev/null 2>&1; then break; fi
  sleep 1
done
for repeat in 1 2 3; do
  policies=(RoundRobin LeastOutstanding QueueAware PrefixAware)
  for ((i=0;i<4;i++)); do
    policy=${policies[(i + repeat - 1)%4]}
    k patch inferenceservice fixture --type merge -p "{\"spec\":{\"policy\":\"$policy\"}}" >> "$out/rollouts.log"
    k rollout restart deployment/fixture >> "$out/rollouts.log"
    k rollout status deployment/fixture --timeout=110s >> "$out/rollouts.log"
    sleep 4
    "${PYTHON_BIN:-python3}" -m scripts.kube_bench --policy "$policy" --repeat "$repeat" --out "$out/$policy-$repeat.json"
  done
done
curl --noproxy '*' -fsS http://127.0.0.1:18180/metrics > "$out/router.prom"
