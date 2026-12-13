# Evaluate the released OpenScholar reranker

This experiment measures how a scientific passage reranker transfers to the manuscript's paper-ranking task. Score each query and candidate with the released OpenScholar checkpoint, without DORIS-MAE training. Use the same ordered pools and title-and-abstract inputs as the matched CoRank protocol wherever the cohorts overlap. The checkpoint is a BGE-based cross-encoder with one relevance logit per pair. [OpenScholar paper](https://www.nature.com/articles/s41586-025-10072-4) · [Pinned model release](https://huggingface.co/OpenSciLM/OpenScholar_Reranker/tree/f371d9d9a5c47d5b89dfa130d8d6fa303f27126e)

## 1. Set up one evaluation job

Use the virtual environment created in [step 1 of the revision study](README.md#1-set-up-a-persistent-workspace). In each new Bash pane, change into the repository directory containing `benchmarks/` and `resources/`, then run this block. It restores the paths used by the later steps and selects the first eligible GPU by UUID, excluding physical GPU 0. If the study workspace is in a custom location, set `WORK` to that path first.

```bash
resume_openscholar() {
    export ROOT="$PWD"
    export KIT="$ROOT/benchmarks/revision_study"
    export WORK="${WORK:-$(dirname "$ROOT")/hria-budget-study}"
    if [[ ! -f "$KIT/openscholar.py" || ! -x "$WORK/venv/bin/python" ]]; then
        printf 'Check the repository and study paths: ROOT=%s WORK=%s\n' "$ROOT" "$WORK" >&2
        return 1
    fi
    source "$WORK/venv/bin/activate" || return 1
    export TMPDIR="$WORK/tmp" PIP_CACHE_DIR="$WORK/cache/pip" HF_HOME="$WORK/hf"
    mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" || return 1
    mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader |
        awk -F', *' '$1 ~ /^[1-9][0-9]*$/ && $2 ~ /^GPU-/ {print $2}')
    export OS_GPU="${gpu_ids[0]:-}" CUDA_VISIBLE_DEVICES="${gpu_ids[0]:-}"
    if [[ -z "$OS_GPU" ]]; then
        printf 'No GPU with a physical index above 0 was found.\n' >&2
        return 1
    fi
    export OS_RUN="$WORK/openscholar"
    printf 'Ready. Python=%s GPU=%s\n' "$(command -v python)" "$OS_GPU"
}
resume_openscholar
```

Once the pane prints `Ready`, run the setup block below in the same pane. After setup succeeds, continue to step 2.

```bash
if bash -Eeuo pipefail <<'SETUP'
: "${OS_GPU:?Run the resume block above first}" "${OS_RUN:?Run the resume block above first}"
cd "$ROOT"
source "$WORK/venv/bin/activate"
mkdir -p "$OS_RUN"/{inputs,pilot,runs,results}
exec > >(tee -a "$OS_RUN/setup.log") 2>&1
trap 'printf "Failed (exit %s): %s\n" "$?" "$BASH_COMMAND" >&2' ERR
python -m pip install sentencepiece protobuf
python -m pip check
python -m pip freeze > "$OS_RUN/packages.txt"
cp "$WORK/gpus.csv" "$OS_RUN/"
sha256sum "$KIT/openscholar.py" benchmarks/corank/{prepare,score}.py > "$OS_RUN/code.sha256"
SETUP
then
    printf 'OpenScholar setup complete. Continue to step 2.\n'
else
    printf 'Setup stopped. Review the error above.\n' >&2
fi
```

Before inspecting scores, record the primary comparison as **historical DORIS-MAE fine-tuned Llama 3.1 8B minus released OpenScholar**. On LitSearch, average each query's paired differences equally over BM25, GRIT and Qwen3. On CSFCube, pool the cases for inference and cluster by source paper. Within each dataset apply Holm correction across its two primary endpoints. The script implements this comparison. Display other systems alongside these rows and label any additional tests separately.

## 2. Prepare and verify the four input pools

Export the pinned LitSearch corpus once so all three retrievers use the same text. If working offline, copy the same corpus to `$OS_RUN/corpus_clean.jsonl` with `corpusid`, `title` and `abstract` fields and retain its revision and checksum. The following export requires Hub access or a populated dataset cache.

```bash
python - "$OS_RUN" <<'PY'
import sys
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
out = Path(sys.argv[1])
repo = "princeton-nlp/LitSearch"
rev = "9573fb284a1026c998df47024b888a163f0f0e25"
assert HfApi().dataset_info(repo, revision=rev).sha == rev
rows = load_dataset(repo, "corpus_clean", revision=rev, split="full")
assert len(rows) == 64183
rows.select_columns(["corpusid", "title", "abstract"]).to_json(str(out / "corpus_clean.jsonl"))
(out / "corpus-revision.txt").write_text(rev + "\n")
PY
sha256sum "$OS_RUN/corpus_clean.jsonl" > "$OS_RUN/corpus.sha256"

for r in bm25 grit qwen3; do
    python benchmarks/corank/prepare.py --dataset litsearch --retriever "$r" \
        --corpus-jsonl "$OS_RUN/corpus_clean.jsonl" --out "$OS_RUN/inputs/$r"
    python benchmarks/corank/prepare.py --dataset litsearch --retriever "$r" \
        --out "$OS_RUN/inputs/$r" --verify
done
python benchmarks/corank/prepare.py --dataset csfcube --out "$OS_RUN/inputs/csfcube"
python benchmarks/corank/prepare.py --dataset csfcube --out "$OS_RUN/inputs/csfcube" --verify
```

Each LitSearch cohort must have 597 queries and exactly 100 candidates per query. LitSearch documents use a 300-word prefix. CSFCube must have 50 query–facet cases from 34 source papers. Use the full released candidate pools (88–253), the retained generative harness's abstract-sentence-list formatting and a query without an explicit facet label. Facets select the pools and judgments. For an existing prepared directory, run the corresponding `--verify` command. One additional check compares the actual case and text hashes to the completed CoRank experiments.

```bash
python - "$OS_RUN" <<'PY'
import json, sys
from pathlib import Path
# Values from lit/manifest.json and csf/manifest.json inside the checksum-verified
# results/corank/corank-{lit,csf}-paper.tar.gz archives (cases, then corpus).
expected = {
    "qwen3": ("4960dd458570eacaa6ca0604805a8da79199fe7d65ebab0cabba2ff801bf8990",
              "d416e5de7d879ebdb15568633fc65135745c5d16f2c22111c5adcb71d0f4753c"),
    "csfcube": ("21e081cddfb3ea8e8c5edc965283f008692486c88e8400adb6ff84f191b04ac0",
                "0557e34281c63f5a4eb4c6f494f13000c3cfc263e9b6bbade443f4f6cc931961"),
}
for cohort, hashes in expected.items():
    new = json.loads((Path(sys.argv[1]) / "inputs" / cohort / "manifest.json").read_bytes())
    for field, checksum in zip(("cases_sha256", "corpus_sha256"), hashes):
        assert new[field] == checksum, (cohort, field)
    print(cohort, "matches archived CoRank inputs")
PY
```

## 3. Pilot the pinned checkpoint

The runner loads the model and tokenizer at commit `f371d9d9a5c47d5b89dfa130d8d6fa303f27126e`. It evaluates in FP32, caps each query–paper pair at **512 tokens including special tokens**, and truncates the longer sequence first. It sorts raw logits in descending order and preserves input order on ties. The pair limit and truncation policy are settings for this transfer evaluation. Save the model and tokenizer in the Hugging Face cache on first use.

```bash
(
    set -u
    cd "$ROOT" || exit 1
    export CUDA_VISIBLE_DEVICES="${OS_GPU:?Select the OpenScholar GPU first}"
    for cohort in qwen3 csfcube; do
        log="$OS_RUN/pilot/$cohort.log"
        printf 'Starting %s. Log: %s\n' "$cohort" "$log"
        printf '\nStarted %s on GPU %s\n' "$(date -Is)" "$OS_GPU" >> "$log" || exit 1
        "$WORK/venv/bin/python" -X faulthandler -u "$KIT/openscholar.py" rank \
            "$OS_RUN/inputs" "$cohort" "$OS_RUN/pilot/$cohort.json" --limit 2 >> "$log" 2>&1
        status=$?
        printf 'Exit %d at %s\n' "$status" "$(date -Is)" >> "$log"
        tail -n 8 "$log"
        if (( status != 0 )); then exit "$status"; fi
    done
)
```

After both pilots finish, validate the two output files. If the terminal disconnects, reconnect to the VM and inspect `tmux ls`, `pgrep -au "$USER" -f '[o]penscholar.py rank'`, and the pilot outputs and logs in `$WORK/openscholar/pilot/` before retrying. Each cohort writes its JSON after its last case.

```bash
python - "$OS_RUN/pilot" <<'PY'
import json, math, sys
from pathlib import Path
for cohort in ("qwen3", "csfcube"):
    path = Path(sys.argv[1]) / f"{cohort}.json"
    rows = json.loads(path.read_bytes())["rows"]
    assert len(rows) == 2
    for row in rows:
        ids, scores = row["candidates"], row["scores"]
        assert len(ids) == len(set(ids)) == len(scores) and all(map(math.isfinite, scores))
        assert row["ranked"] == [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])]
        print(path.stem, row["qid"], len(ids), min(scores), max(scores))
PY
```

Inspect the score ranges; constant scores across every candidate warrant checking the loaded head and input texts. If the batch exceeds available memory, reduce `--batch-size` from 16 to 8 or 4 and use that setting for the four full cohorts. The pilot lives in a separate directory.

## 4. Run all four cohorts

```bash
for cohort in bm25 grit qwen3 csfcube; do
    CUDA_VISIBLE_DEVICES="${OS_GPU:?Select the OpenScholar GPU first}" python -u "$KIT/openscholar.py" rank \
        "$OS_RUN/inputs" "$cohort" "$OS_RUN/runs/$cohort.json" --batch-size 16 \
        2>&1 | tee "$OS_RUN/$cohort.log"
done
```

Each completed file records the checkpoint, input hashes, settings, ordered candidate IDs, one logit per input candidate and the final ranked IDs. Expect **59,700 pairs per LitSearch retriever** and **6,244 pairs on CSFCube**. An interrupted cohort can be rerun individually; the runner writes the file atomically after its last case. Use a fresh results directory if changing the protocol.

## 5. Rescore and build the manuscript rows

Run on CPU from the repository root in the active environment. The `score` command verifies the saved input hashes, complete coverage, candidate order, logits and ranking permutations against retained reference cases.

```bash
python "$KIT/openscholar.py" score "$OS_RUN/inputs" "$OS_RUN/runs" "$OS_RUN/results"
python resources/CSFCube/eval_scripts/ranking_eval.py eval_pool_ranking \
    --gold_path resources/CSFCube --ranked_path "$OS_RUN/results" \
    --experiment openscholar --facet all | tee "$OS_RUN/results/official-csfcube.txt"
cat "$OS_RUN/results/summary.json"
```

- **LitSearch.** Put one OpenScholar row per retriever in the matched table. Report R@20, descriptive R@5 and nDCG@20 as percentages (multiply the stored fractions by 100). Keep retrieval-only, RankZephyr, Qwen3-Reranker, released/adapted GTE and the chosen Llama/Gemma rows identified by retriever. The completed CoRank LitSearch run covers Qwen3 only. Read the planned contrast from `litsearch_retriever_mean_FT_minus_OpenScholar`. The scorer bootstraps queries and uses a two-sided paired sign-flip test with 10,000 draws each. Convert differences and confidence limits to percentage points.
- **CSFCube.** Use the official **test** equal-fold R@20 and NDCG%20. Check those two columns against `summary.json` to four decimals. NDCG%20 uses the top 20 percent of each pool. Report the 50-case pooled difference and 34-paper clustered interval from `csfcube_pooled_FT_minus_OpenScholar` separately. The test-family adjustments and pointwise intervals are recorded in the summary.
- **Reproduction.** Retain the package and hardware records, code hashes, corpus revision, prepared inputs, four full runs, per-query scores, official evaluator output and summary. The saved logits permit rescoring without loading the checkpoint. Record the model's prior synthetic ranking supervision and the use of title-and-abstract candidates in the manuscript.
