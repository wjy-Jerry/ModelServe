#!/usr/bin/env bash
# Run with vLLM 0.10.2 and Transformers 4.57.6 in an isolated WSL environment.
set -euo pipefail
checkpoint=$(realpath "${1:?Specify the verified HF snapshot}")
out=$(realpath -m "${2:-runtime/agent-performance}")
arm=${3:-all}
mkdir -p "$out"
expected=fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
printf '%s  %s\n' "$expected" "$checkpoint/model.safetensors" | sha256sum -c -
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_SERVER_DEV_MODE=1
python -m scripts.agent_workload --model "$checkpoint" --out "$out/workload.json"
pid=
stop() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap stop EXIT
for item in baseline prefix-on budget-128 budget-1536 budget-3072 chunk-off kv-64 dispatch graphs kv-40 prefix-graphs seqs-8; do
    [[ $arm = all || $item = "$arm" ]] || continue
    prefix=--no-enable-prefix-caching
    chunk=--enable-chunked-prefill
    execution=eager
    kv=268435456
    budget=512
    seqs=4
    case "$item" in
        prefix-on) prefix=--enable-prefix-caching ;;
        budget-128) budget=128 ;;
        budget-1536) budget=1536 ;;
        budget-3072) budget=3072 ;;
        chunk-off) chunk=--no-enable-chunked-prefill; budget=3072 ;;
        kv-64) kv=67108864 ;;
        kv-40) kv=41943040 ;;
        graphs) execution=graphs ;;
        prefix-graphs) execution=graphs; prefix=--enable-prefix-caching ;;
        seqs-8) seqs=8 ;;
    esac
    log="$out/$item-engine.log"
    printf '%s\n' "$item $prefix $chunk budget=$budget kv=$kv seqs=$seqs execution=$execution" > "$log"
    MODELSERVE_ENGINE_BIND=127.0.0.1 MODELSERVE_ENGINE_EXECUTION="$execution" \
        bash scripts/vllm_wsl.sh "$checkpoint" "$prefix" "$chunk" \
        --max-num-batched-tokens "$budget" --max-num-seqs "$seqs" --kv-cache-memory-bytes "$kv" >> "$log" 2>&1 &
    pid=$!
    ready=no
    for ((attempt=0; attempt<120; attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:18092/health >/dev/null 2>&1; then
            ready=yes
            break
        fi
        sleep 1
    done
    if [[ $ready = yes ]]; then
        if [[ $item = dispatch ]]; then
            for mode in fifo shortest; do
                python -m scripts.agent_perf --condition "$item-$mode" --dispatch "$mode" --slots 4 \
                  --startup "$log" --workload "$out/workload.json" --out "$out/$item-$mode.json" \
                  > "$out/$item-$mode.log" 2>&1 || echo "Condition failed: $item-$mode"
            done
        else
            python -m scripts.agent_perf --condition "$item" --startup "$log" --workload "$out/workload.json" \
              --out "$out/$item.json" > "$out/$item.log" 2>&1 || echo "Condition failed: $item"
        fi
    else
        echo "Engine startup failed: $item"
    fi
    stop
done
