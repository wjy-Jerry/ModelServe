#!/usr/bin/env bash
# Validate the Linux llama.cpp CUDA release with WSL's GPU device in a disposable container.
set -euo pipefail
runtime=$(realpath "${1:?Pass the extracted Linux llama.cpp and CUDA runtime directory}")
weights=$(realpath "${2:?Pass the pinned F16 GGUF file}")
artifact=${3:-runtime/gpu-container}
mkdir -p "$artifact"
exe=$(find "$runtime" -type f -name llama-server -print -quit)
libs=$(find "$runtime" -type f -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -)
test -x "$exe"
test -c /dev/dxg
image=${MODELSERVE_GPU_IMAGE:-ubuntu:24.04}
port=${MODELSERVE_GPU_PORT:-18097}
name="modelserve-gpu-probe-$$"
docker run -d --rm --name "$name" --device /dev/dxg --publish "127.0.0.1:$port:8080" \
  --mount "type=bind,source=$runtime,target=$runtime,readonly" \
  --mount "type=bind,source=$weights,target=/model/f16.gguf,readonly" \
  --mount type=bind,source=/usr/lib/wsl/lib,target=/usr/lib/wsl/lib,readonly \
  --mount type=bind,source=/usr/lib/wsl/drivers,target=/usr/lib/wsl/drivers,readonly \
  --mount type=bind,source=/usr/lib/x86_64-linux-gnu,target=/wsllib,readonly \
  --env "LD_LIBRARY_PATH=$libs:/usr/lib/wsl/lib:/wsllib" "$image" \
  "$exe" --model /model/f16.gguf --alias qwen-local --host 0.0.0.0 --port 8080 \
  --ctx-size 512 --parallel 1 --n-gpu-layers 99 -lv 4
cleanup() {
  docker logs "$name" >"$artifact/engine.log" 2>&1 || true
  docker stop --time 3 "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
ready=0
for i in $(seq 1 110); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  docker inspect "$name" >/dev/null 2>&1 || exit 1
  sleep 0.5
done
test "$ready" -eq 1
curl -fsSN --max-time 10 "http://127.0.0.1:$port/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data '{"model":"qwen-local","messages":[{"role":"user","content":"What is 2 + 3? Answer only the number."}],"stream":true,"max_tokens":8,"temperature":0}' \
  >"$artifact/sse.txt"
docker logs "$name" 2>&1 | grep -E 'offloaded [1-9][0-9]*/[0-9]+ layers to GPU'
grep -F 'data: [DONE]' "$artifact/sse.txt"
