#!/usr/bin/env bash
set -euo pipefail
cluster=${KIND_CLUSTER:-modelserve-kube}
namespace=${NAMESPACE:-modelserve}
image=${IMAGE:-modelserve-kube:dev}
release=${RELEASE:-modelserve}
cd "$(dirname "$0")/../.."
kind load docker-image "$image" --name "$cluster"
helm upgrade --install "$release" kube/helm/modelserve --kube-context "kind-$cluster" \
  --create-namespace -n "$namespace" --set "image.repository=${image%:*},image.tag=${image##*:}" \
  --set demo.enabled=true "$@"
kubectl --context "kind-$cluster" -n "$namespace" wait --for=condition=Ready inferenceservice/fixture --timeout=145s
kubectl --context "kind-$cluster" -n "$namespace" rollout status deployment/fixture --timeout=150s
