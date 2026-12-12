#!/usr/bin/env bash
# Bash on the experiment VM. Usage: paper-run.sh {archive-lit|features-pilot|serve|rank-pilot|features-full|rank-full|archive-csf}
set -euo pipefail
script_path=$(realpath "${BASH_SOURCE[0]}")
source /mnt/pve/cephfs-nvme/cosminc/andreij/corank/session.sh
export CUDA_VISIBLE_DEVICES=GPU-27e9dc63-f122-79de-94a8-df3073ef342d
export CORANK_PORT=40289
export XDG_CACHE_HOME="$CORANK_WORK/cache" HF_HOME="$CORANK_WORK/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" TMPDIR="$CORANK_WORK/tmp" PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$KIT/../.."

features() {
    local cache="$CORANK_WORK/csf.sqlite" log before after
    local -a args=(--prepared "$CORANK_WORK/csf" --cache "$cache" --batch-size "$FEATURE_BATCH" "$@")
    "$GPU_PY" -c 'import os,torch; assert torch.cuda.device_count()==1; p=torch.cuda.get_device_properties(0); assert str(p.uuid).lower().removeprefix("gpu-")==os.environ["CUDA_VISIBLE_DEVICES"].lower().removeprefix("gpu-"); print("GPU 5 verified:", p.name)'
    mkdir -p "$CORANK_WORK/extraction-logs"
    count_docs() {
        if [[ ! -f "$cache" ]]; then echo 0; return; fi
        "$CPU_PY" -c 'import sqlite3,sys; print(sqlite3.connect(sys.argv[1]).execute("select count(*) from docs").fetchone()[0])' "$cache"
    }
    local stalled=0
    while true; do
        before=$(count_docs)
        log=$(mktemp "$CORANK_WORK/extraction-logs/csf-XXXXXXXX.log")
        echo "Extracting CSFCube features. Log: $log"
        if "$GPU_PY" "$KIT/features.py" extract "${args[@]}" --model-dir "$QWEN_DIR" >"$log" 2>&1; then break; fi
        tail -n 16 "$log"
        grep -q '^ValueError: Invalid extracted features for .*Valid papers saved\. Rerun extract to retry\.$' "$log" || return 1
        after=$(count_docs)
        if (( after > before )); then stalled=0; else stalled=$((stalled+1)); fi
        if (( stalled >= 2 )); then echo "No progress on two retries. Inspect $log"; return 1; fi
    done
    "$GPU_PY" - "$KIT/features.py" embed "${args[@]}" --model-dir "$CONTRIEVER_DIR" <<'PY'
import os, runpy, sys
from unittest.mock import patch
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
# CUDA exposes only physical GPU 5. Contriever expects a process-local index.
with patch("GPUtil.getAvailable", return_value=[0]):
    runpy.run_path(sys.argv[0], run_name="__main__")
PY
}

rank() {
    curl -fsS --retry 60 --retry-connrefused --retry-delay 5 "http://127.0.0.1:$CORANK_PORT/v1/models" |
        "$CPU_PY" -c 'import json,sys; assert "corank-llama8" in [m["id"] for m in json.load(sys.stdin)["data"]]'
    bash "$KIT/matched.sh" rank csfcube "$@"
    bash "$KIT/matched.sh" score csfcube "$@"
}

archive() (
    cd "$CORANK_WORK"
    tag=$1
    meta="$tag-paper-metadata"
    mkdir -p "$meta"
    "$CPU_PY" - "$tag" "$meta" <<'PY'
import json, sqlite3, sys
from pathlib import Path
tag, meta = sys.argv[1], Path(sys.argv[2])
expected = {"lit": 597, "csf": 50}[tag]
runs = Path(tag + "-runs")
summary = json.loads(Path(tag + "-scores/summary.json").read_text())
cases = [json.loads(line) for line in Path(tag, "cases.jsonl").read_text().splitlines()]
assert len(cases) == summary["cases"] == expected and "FT_minus_CoRank_pooled" in summary
diagnostics = []
for case in cases:
    name = case["qid"] + ".json"
    coarse = json.loads((runs / "coarse" / name).read_text())
    fine = json.loads((runs / name).read_text())["fine"]
    diagnostics.append(dict(qid=case["qid"], pool=len(case["candidates"]),
                            coarse_parsed=coarse["parsed"], fine_parsed=fine["parsed"],
                            coarse_finish=coarse["finish_reason"], fine_finish=fine["finish_reason"]))
report = dict(cases=expected, coarse_under_20=sum(r["coarse_parsed"] < 20 for r in diagnostics),
              coarse_length=sum(r["coarse_finish"] == "length" for r in diagnostics),
              fine_length=sum(r["fine_finish"] == "length" for r in diagnostics))
with sqlite3.connect(Path(tag + ".sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
    report["timed_batches_seconds"] = dict(db.execute("select stage,sum(seconds) from timings group by stage"))
    assert db.execute("select count(*) from docs").fetchone()[0] == json.loads(Path(tag,"manifest.json").read_text())["papers"]
    with (meta / "document-features.jsonl").open("w", encoding="utf-8") as out:
        for key, analysis in db.execute("select id,analysis from docs order by id"):
            print(json.dumps(dict(id=key, analysis=json.loads(analysis)), ensure_ascii=False), file=out)
(meta / "per-case-parsing.json").write_text(json.dumps(diagnostics, indent=2))
(meta / "diagnostics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
PY
    "$CPU_PY" -m pip list --format=freeze > "$meta/cpu-packages.txt"
    "$GPU_PY" -m pip list --format=freeze > "$meta/gpu-packages.txt"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,uuid,driver_version --format=csv > "$meta/hardware.csv"
    git -C "$CORANK_SRC" rev-parse HEAD > "$meta/corank-commit.txt"
    for name in CUDA_VISIBLE_DEVICES CORANK_PORT CORANK_CONTEXT FEATURE_BATCH LLAMA_REVISION; do
        printf '%s=%s\n' "$name" "${!name}"
    done > "$meta/session-settings.txt"
    tar -czf "$meta/benchmark-code.tar.gz" -C "$KIT" --exclude=work --exclude=__pycache__ .
    cp "$script_path" "$meta/paper-run.sh"
    cp "$KIT/../../resources/tools/paired_statistical_uncertainty.py" "$meta/"
    cp "$KIT/../../resources/LitSearch/evaluate_results.py" "$meta/"
    cp "$KIT/../../resources/CSFCube/eval_scripts/ranking_eval.py" "$meta/"
    files=("$tag" "$tag-runs" "$tag-scores" "$tag-baselines" "$meta" model-snapshots.txt)
    if [[ "$tag" == lit ]]; then files+=(lit-keyword-exceptions.json recover_lit_keywords.py); fi
    if [[ "$tag" == csf ]]; then test -s csf-scores/official-evaluator.txt; test -s csf-scores/test-pid2pool-csfcube-corank-all-perq.csv; fi
    out="corank-$tag-paper.tar.gz"
    tar -czf "$out.tmp" "${files[@]}"
    mv "$out.tmp" "$out"
    sha256sum "$out" > "$out.sha256"
    ls -lh "$out" "$out.sha256"
)

case "${1:-}" in
    archive-lit) archive lit ;;
    features-pilot) features --limit 1 ;;
    serve) exec bash "$KIT/matched.sh" serve ;;
    rank-pilot)
        rank 1
        "$CPU_PY" -c 'import json,sys,pathlib; w=pathlib.Path(sys.argv[1]); q=json.loads((w/"csf/cases.jsonl").open().readline())["qid"]; p=w/"csf-runs"; c=json.loads((p/"coarse"/(q+".json")).read_text()); f=json.loads((p/(q+".json")).read_text())["fine"]; print(q, "coarse", c["parsed"],c["finish_reason"], "fine", f["parsed"],f["finish_reason"])' "$CORANK_WORK"
        ;;
    features-full) features ;;
    rank-full)
        rank
        "$CPU_PY" resources/CSFCube/eval_scripts/ranking_eval.py eval_pool_ranking \
            --gold_path resources/CSFCube --ranked_path "$CORANK_WORK/csf-scores" \
            --experiment corank --facet all | tee "$CORANK_WORK/csf-scores/official-evaluator.txt"
        ;;
    archive-csf) archive csf ;;
    *) echo "Use archive-lit, features-pilot, serve, rank-pilot, features-full, rank-full or archive-csf." >&2; exit 2 ;;
esac
