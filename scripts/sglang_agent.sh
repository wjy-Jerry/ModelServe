#!/usr/bin/env bash
# Run in the separate SGLang 0.5.5 / Transformers 4.57.1 environment.
set -euo pipefail
checkpoint=$(realpath "${1:?Pass a verified HF snapshot}")
out=$(realpath -m "${2:?Pass the Agent matrix output directory}")
printf '%s  %s\n' fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe \
  "$checkpoint/model.safetensors" | sha256sum -c -
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
log="$out/sglang-engine.log"
python -m sglang.launch_server --model-path "$checkpoint" --served-model-name qwen-local \
  --host 127.0.0.1 --port 18093 --dtype float16 --context-length 3072 --max-running-requests 4 \
  --mem-fraction-static .35 --chunked-prefill-size 512 --disable-radix-cache --disable-cuda-graph \
  --attention-backend triton --sampling-backend pytorch --enable-metrics > "$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for ((i=0;i<110;i++)); do
  kill -0 "$pid" 2>/dev/null || exit 1
  if curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:18093/health >/dev/null 2>&1; then
     python -m scripts.agent_perf --engine sglang --condition sglang --url http://127.0.0.1:18093 \
       --workload "$out/workload.json" --startup "$log" --out "$out/sglang.json" > "$out/sglang.log" 2>&1
     exit $?
  fi
  sleep 1
done
exit 1
