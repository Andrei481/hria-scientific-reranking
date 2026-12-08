#!/usr/bin/env bash
# Run from Bash on the GPU host. All paths are quoted to support spaces.
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work="${CORANK_WORK:-$kit/work}"
cpu="${CPU_PY:-python}"
gpu="${GPU_PY:-python}"
src="${CORANK_SRC:-$work/upstream}"
if [[ -z "${CORANK_SRC:-}" && ! -d "$src" ]]; then src="$kit/vendor/corank"; fi
action="${1:-}"
dataset="${2:-litsearch}"
case "$dataset" in
    litsearch) tag=lit ;;
    csfcube) tag=csf ;;
    *) echo "Use litsearch or csfcube." >&2; exit 2 ;;
esac
limit=()
if [[ -n "${3:-}" ]]; then limit=(--limit "$3"); fi
prepared="$work/$tag"
cache="$work/$tag.sqlite"
runs="$work/$tag-runs"
case "$action" in
    features)
        "$gpu" "$kit/features.py" extract --prepared "$prepared" --cache "$cache" --upstream "$src" \
            --model-dir "${QWEN_DIR:?set QWEN_DIR}" --batch-size "${FEATURE_BATCH:-32}" "${limit[@]}"
        "$gpu" "$kit/features.py" embed --prepared "$prepared" --cache "$cache" --upstream "$src" \
            --model-dir "${CONTRIEVER_DIR:?set CONTRIEVER_DIR}" "${limit[@]}"
        ;;
    serve)
        exec "$gpu" -m vllm.entrypoints.openai.api_server --model "${LLAMA_DIR:?set LLAMA_DIR}" \
            --served-model-name corank-llama8 --host 127.0.0.1 --port "${CORANK_PORT:-8000}" \
            --max-model-len "${CORANK_CONTEXT:-32768}" --generation-config vllm
        ;;
    rank)
        "$cpu" "$kit/run.py" --prepared "$prepared" --cache "$cache" --upstream "$src" --out "$runs" \
            --endpoint "http://127.0.0.1:${CORANK_PORT:-8000}/v1" \
            --model-revision "${LLAMA_REVISION:-$(basename "${LLAMA_DIR:?set LLAMA_DIR}")}" "${limit[@]}"
        ;;
    score)
        suffix=""; if [[ -n "${3:-}" ]]; then suffix="-pilot-$3"; fi
        "$cpu" "$kit/score.py" --dataset "$dataset" --prepared "$prepared" --runs "$runs" \
            --out "$work/$tag-scores$suffix" "${limit[@]}"
        ;;
    *) echo "Usage: bash matched.sh {features|serve|rank|score} {litsearch|csfcube} [first_N_cases]" >&2; exit 2 ;;
esac
