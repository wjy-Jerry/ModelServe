#!/usr/bin/env bash
# Use from an isolated WSL environment with vLLM 0.10.2 and Transformers 4.57.6.
set -euo pipefail
checkpoint=${1:?Pass the absolute path to the pinned Qwen checkpoint}
shift
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
execution=(--enforce-eager)
if [[ ${MODELSERVE_ENGINE_EXECUTION:-eager} = graphs ]]; then
  execution=()
fi
exec vllm serve "$checkpoint" --served-model-name qwen-local \
  --host "${MODELSERVE_ENGINE_BIND:-127.0.0.1}" --port 18092 --dtype half \
  --gpu-memory-utilization 0.56 --max-model-len 3072 --max-num-seqs 4 \
  --max-num-batched-tokens 512 --enable-chunked-prefill --no-enable-prefix-caching \
  "${execution[@]}" --generation-config vllm "$@"
