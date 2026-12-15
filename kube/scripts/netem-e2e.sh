#!/usr/bin/env bash
# Apply a bounded egress delay only within one disposable fixture Pod's network namespace.
set -euo pipefail
namespace=${NAMESPACE:-modelserve}
[[ $(kubectl config current-context) == kind-* ]]
read -r pod node ip < <(kubectl -n "$namespace" get pods -l inference.modelserve.io/model=fixture \
  -o jsonpath='{range .items[0]}{.metadata.name}{" "}{.spec.nodeName}{" "}{.status.podIP}{"\n"}{end}')
test -n "$ip"
sandbox=$(docker exec "$node" crictl pods --namespace "$namespace" --name "^$pod$" -q | head -1)
test -n "$sandbox"
pid=$(docker exec "$node" crictl inspectp "$sandbox" | python3 -c 'import json,sys; print(json.load(sys.stdin)["info"]["pid"])')
[[ $pid =~ ^[1-9][0-9]*$ ]]
tc_pod(){ docker exec "$node" nsenter -t "$pid" -n tc "$@"; }
sample(){
  printf '%s\n' "$1"
  for i in 1 2 3; do
    docker exec "$node" curl --noproxy '*' --max-time 3 -fsS -o /dev/null -w '%{time_total}\n' "http://$ip:8000/health"
  done
}
sample "baseline seconds"
tc_pod qdisc add dev eth0 root netem delay 70ms
trap 'tc_pod qdisc del dev eth0 root' EXIT
sample "70ms egress delay seconds"
tc_pod qdisc del dev eth0 root
trap - EXIT
sample "after removing delay seconds"
