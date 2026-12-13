# Revision experiments for scientific reranking

Run the Bash commands from the **repository root containing `benchmarks/` and `resources/`** on a Linux VM. After setting up the environment in step 1, start with the [OpenScholar experiment](openscholar.md) for a second recent external baseline. It requires inference only. Steps 2–5 below measure the effect of parent-query budget on GTE. Step 6 audits existing CoRank generations on CPU and can run while a GPU is busy. Step 7 is an optional check against the original authors' release.

## 1. Set up a persistent workspace

In a Bash prompt inside tmux, change into the repository root. Choose a writable volume with space for package downloads, temporary files, model and dataset caches, nine full-parameter checkpoints and rankings. By default the study directory is a sibling of the checkout. If retrying after a space error, explicitly export `WORK` to a directory on the larger volume before pasting the block. The setup honors an existing value. It runs in a child Bash process and records its output in `$WORK/logs/setup.log`.

On the experiment VM, reserve physical GPU **0** and use the cards with higher `nvidia-smi` indices. Repeat the selection in each new tmux pane used to launch jobs. The shell defaults to the first eligible card. The GTE queue assigns one eligible UUID to each worker. Within a worker the assigned card appears as `cuda:0`. [NVIDIA CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

```bash
mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader |
    awk -F', *' '$1 ~ /^[1-9][0-9]*$/ && $2 ~ /^GPU-/ {print $2}')
export GPU_LIST="${gpu_ids[*]}"
export CUDA_VISIBLE_DEVICES="${gpu_ids[0]:-}"
printf 'Eligible GPU UUIDs: %s\n' "$GPU_LIST"
```

```bash
export ROOT="$PWD"
export KIT="$ROOT/benchmarks/revision_study"
export WORK="${WORK:-$(dirname "$ROOT")/hria-budget-study}"
export TMPDIR="$WORK/tmp"
export PIP_CACHE_DIR="$WORK/cache/pip"
export CONDA_PKGS_DIRS="$WORK/cache/conda-pkgs"
export HF_HOME="$WORK/hf"
export GTE="$ROOT/resources/New folder/ranking_pretrained_compact_baseline"
if bash -Eeuo pipefail <<'SETUP'
mkdir -p "$WORK/logs" "$WORK/splits" "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$HF_HOME"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1
trap 'printf "Failed (exit %s): %s\n" "$?" "$BASH_COMMAND" >&2' ERR
printf '\nSetup in %s at %s\n' "$ROOT" "$(date -Is)"
df -h "$WORK" "$TMPDIR"
if [[ ! -f "$GTE/requirements-gte-modernbert.txt" ]]; then
    printf 'Missing dependency file: %s/requirements-gte-modernbert.txt\n' "$GTE" >&2
    exit 1
fi
: "${GPU_LIST:?No eligible GPUs selected. Run the GPU selection block in this pane.}"
nvidia-smi --query-gpu=index,uuid,name,memory.free,driver_version --format=csv | tee "$WORK/gpus.csv"
setup_python=""
for candidate in python3.11 python3.12 python3 python "$WORK/python311/bin/python"; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))'; then
        setup_python="$candidate"
        break
    fi
done
if [[ -z "$setup_python" ]]; then
    conda_exe="${CONDA_EXE:-conda}"
    if ! command -v "$conda_exe" >/dev/null; then
        printf 'Load Python 3.11 or 3.12, or activate Conda, then rerun step 1.\n' >&2
        exit 1
    fi
    "$conda_exe" create --yes --prefix "$WORK/python311" python=3.11
    setup_python="$WORK/python311/bin/python"
fi
"$setup_python" --version
"$setup_python" -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install -r "$GTE/requirements-gte-modernbert.txt"
python -m pip check
python -c 'import numpy, pyarrow, datasets; from datasets import Dataset; assert Dataset.from_dict({"x": [1]})[0]["x"] == 1; print("NumPy", numpy.__version__, "PyArrow", pyarrow.__version__, "Datasets", datasets.__version__)'
python -m pip freeze > "$WORK/packages.txt"
python -c 'import os, torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected exactly one visible CUDA device"; print("cuda:0", torch.cuda.get_device_name(0), os.environ["CUDA_VISIBLE_DEVICES"]); assert torch.cuda.is_bf16_supported(), "The selected GPU lacks BF16 support"'
SETUP
then
    source "$WORK/venv/bin/activate"
    printf 'Setup complete. Active Python: %s\n' "$(command -v python)"
else
    printf 'Setup stopped. Review the error above. If the log was created, run: tail -n 40 "%s/logs/setup.log"\n' "$WORK" >&2
fi
```

The pinned environment and driver must support H200 BF16. The evaluation notebook downloads the pinned LitSearch corpus and the trainer downloads the released Alibaba-NLP GTE checkpoint. Provide Hub access on first use or prepopulate the cache. Use one process per allocated GPU. The archived training manifest records about 16.34 GiB peak reserved memory for one fit.

## 2. Recover the exact parent budgets

```bash
export DORISMAE_LISTWISE_PATH="$WORK/dorismae_listwise_4494.jsonl"
gzip -dc "$ROOT/resources/New folder/modernbert_supervised_baseline/modernbert_supervised_baseline/dorismae_listwise_4494.jsonl.gz" > "$DORISMAE_LISTWISE_PATH"
echo "7c649c816c78778777afcddc011dafd345a6847d2fd6d4e082b58bad75e5bc4f  $DORISMAE_LISTWISE_PATH" | sha256sum -c -
python "$KIT/prepare.py" "$WORK/splits"
```

The helper reconstructs the Llama notebook's category-balanced shuffle over SHA-256 IDs of full candidate pools. It resolves frozen GTE lists by query, aspect, category, candidate membership and labels. The raw aspect file and frozen lists have different row orders. Within each seed, 10 parents are nested inside 25. Save the JSON manifests with the results. Each records parent IDs, frozen list indices in original order, aspects, lists and document pairs. The match controls **parent supervision**. Each model retains its original training objective and list construction.

| Seed | 10 parents, aspects / lists | 25 parents, aspects / lists | 100 parents, aspects / lists |
|---|---:|---:|---:|
| 42 | 144 / 432 | 348 / 1,044 | 1,498 / 4,494 |
| 2026 | 147 / 441 | 406 / 1,218 | 1,498 / 4,494 |
| 3407 | 160 / 480 | 389 / 1,167 | 1,498 / 4,494 |

## 3. Run one complete fit and evaluation

Use the first eligible UUID from step 1 for the pilot. If setup is already complete, rerun just the GPU selection block in this pane. Each stage launches a fresh Python process to release GPU memory.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
run_job() (
    set -euo pipefail
    local tag="$1" stage logfile status
    export CUDA_VISIBLE_DEVICES="${2:?Missing worker GPU UUID}"
    for stage in train lit csf; do
        local donefile="$WORK/logs/$tag-$stage.done"
        if [[ -f "$donefile" ]]; then continue; fi
        logfile="$WORK/logs/$tag-$stage.log"
        printf 'Starting %s %s on %s. Log: %s\n' "$tag" "$stage" "$CUDA_VISIBLE_DEVICES" "$logfile"
        python -u "$KIT/run.py" "$stage" "$WORK/splits/$tag.json" "$WORK/runs" \
            > "$logfile" 2>&1 || {
                status=$?
                printf '%s %s failed (exit %s). Log: %s\n' "$tag" "$stage" "$status" "$logfile" >&2
                if [[ -f "$logfile" ]]; then tail -n 40 "$logfile" >&2; fi
                exit "$status"
            }
        touch "$donefile" || exit 1
    done
)
export -f run_job
if run_job b10-s42 "${gpu_ids[0]:?No eligible GPU selected}"; then
    cat "$WORK/runs/b10-s42/models/gte_modernbert_dorismae_lambda_seed42/training_manifest.json"
    tail "$WORK/runs/b10-s42/csfcube/metrics-all.txt"
fi
```

Check for 432 training lists, seed 42, actual optimizer steps, a reloadable final checkpoint with two finite smoke scores, 597 queries per LitSearch retriever and 50 pooled CSFCube cases. Training uses the released ranking-pretrained model at revision `204bdd4d405882a9e8ca9452c223fc49f02e8451`, two epochs, LambdaLoss at 20, LR 2e−5, accumulation 8 and maximum pair length 1,024. The final checkpoint is used for both benchmarks. Preserve the training schedule across budgets. Optimizer steps vary with list count.

## 4. Finish the matrix across the eligible GPUs

Run the jobs from the same Bash session after the pilot succeeds. GNU xargs assigns one process slot per eligible card. Each job runs training and both evaluations sequentially on its assigned card.

```bash
(
    set -euo pipefail
    : "${GPU_LIST:?No eligible GPUs selected}"
    read -ra workers <<< "$GPU_LIST"
    for budget in 10 25 100; do
        for seed in 42 2026 3407; do echo "b$budget-s$seed"; done
    done | xargs -r -n1 -P "${#workers[@]}" --process-slot-var=SLOT \
        bash -c 'read -ra ids <<< "$GPU_LIST"; run_job "$1" "${ids[$SLOT]}"' _
)
find "$WORK/logs" -name '*.done' | wc -l   # 27 for nine complete jobs
```

This runs six low-budget fits and three full-budget fits. Only the seed-3407 historical full-budget endpoint is archived. Repeating it gives a direct check on the new environment; the two other seeds complete the full-budget variability estimate. The zero-budget rows use the released weights and are evaluated by each job as a consistency check. Report one zero-budget row. Treat the historical full-budget seed 3407 and its reproduction as the same seed.

Inspect the failing stage log if a job stops. Rerunning the same command skips completed stages and restarts the failed stage. Use a fresh WORK for changed inputs or settings; stage markers apply only to the same experiment. Avoid launching a second copy of the queue against the same directory.

## 5. Build the manuscript comparison

1. Under each job's `litsearch/`, collect the three adapted `*.metrics.json` files and the three released-model files. Use `overall_avg` for R@20, nDCG@20 and descriptive R@5. Verify the 597 query strings, ordered `pre_reranked` top 100, and gold IDs against the corresponding Llama files under `resources/New folder/results_review/*parent_budget_<budget>_seed_<seed>/*/k_100/`. Preserve per-query outputs. The three retrievers are BM25, GRIT and Qwen3.
2. Report each retriever and the equal-weight retriever average within each seed. Then compute the mean and sample SD over the three seeds. Plot budget against absolute score and against change from each model's own released checkpoint. Label the prior ranking supervision of GTE. For Llama, use the historical zero-shot files under `resources/LitSearch/results/reranking/llama3/base/k_100/`. The following command reproduces that reference from this checkout.

   ```bash
   python - <<'PY'
   import json
   from pathlib import Path
   from statistics import mean
   root = Path("resources/LitSearch/results/reranking/llama3/base/k_100")
   rows = [json.loads((root / f"LitSearch.title_abstract.{r}.reranked.metrics.json").read_bytes())["overall_avg"]
           for r in ("bm25", "grit", "qwen3")]
   for metric in ("R@20_percent", "R@5_percent", "NDCG@20_percent"):
       print(metric, round(mean(row[metric] for row in rows), 2))
   PY
   ```

   Expected percentages are 66.33, 48.49 and 47.25, respectively. Use this same reference for each budget.
3. Under each job's `csfcube/`, use the official all-facet equal-fold results in `metrics-all.txt`. Extract **Recall@20** and **NDCG%20**. Retain the all-per-query CSV. Use this dataset as secondary transfer evaluation; identify any Llama comparison available only at full budget.
4. Compare the repeated full-budget seed 3407 and zero-shot outputs with the [historical GTE bundle](<../../resources/New folder/ranking_pretrained_compact_baseline/ranking_pretrained_compact_baseline/>). Investigate differences in pool identity, corpus revision, pair formatting, package versions and score aggregation before combining results. Record actual steps, lists, pairs, elapsed time and environment from the manifests.
5. For uncertainty on a mean contrast across seeds, pair by evaluation case within seed, average the three differences per case, then resample LitSearch queries or CSFCube source papers. Report seed SD separately. A CSFCube interval intended to accompany an equal-fold difference must preserve its fold weighting. State the primary endpoints and comparison family before inspecting results. Three seeds on the same queries do not triple the number of independent test cases.

For the LitSearch budget comparison, a concrete contrast is **100 minus 25 parents**, within each model. Match by query text and retriever. Average the nine paired differences per query (three retrievers × three seeds), then bootstrap the 597 query averages with 10,000 draws. As a check on the join, the retained Llama runs give +0.44 pp for R@20 and −0.70 pp for nDCG@20. Label the existing Llama comparison exploratory. Fix the new GTE contrasts before looking at GTE outputs. In the main figure use 0, 10, 25 and 100 for both models and retain Llama's existing 50- and 75-parent points as additional observations. Keep the primary historical, budget-study and grouped-refit Llama checkpoints labeled separately.

## 6. Audit CoRank fallback from the saved responses (CPU)

**Run the audit locally.** On the Windows checkout containing both CoRank archives, open PowerShell in the directory containing `benchmarks/` and `results/`. The Linux VM can use the same Python command if both archives and their checksum files are present.

1. Use Python 3.11 or 3.12 with the [CPU dependencies](../corank/requirements-cpu.txt). The Windows environment used for the retained audit already has these packages.
2. Run `python -B benchmarks/revision_study/audit_corank.py`. The script verifies both archive checksums, extracts each into its own temporary directory, rescores every query, and checks both the per-query and summary results against the archives.
3. Open the [reviewed replies](../../results/revision_study/corank-audit/reply-review.csv). The deterministic sample contains 40 LitSearch replies and 17 CSFCube replies. The review column records observable formatting and ID patterns. The finish column preserves the server's stop reason. Use the raw response to check each annotation. Sample counts describe strata and should not be presented as population rates.
4. Open the [stage comparison](../../results/revision_study/corank-audit/stage-comparison.json). Multiply the fractions by 100 for manuscript tables. Compare the original order, the coarse ranking and the final ranking within each dataset. Add `--out PATH` to the audit command to keep a separate copy when repeating the analysis.

**Manual reproduction on Linux.** The following blocks expose the same steps and generate a blank review column for independent coding. Run from ROOT. Use a separate CPU environment for the CoRank scorer. Unpack each archive separately because both contain a root-level model-snapshots file.

```bash
"$WORK/venv/bin/python" -m venv "$WORK/cpu"
CPU="$WORK/cpu/bin/python"
"$CPU" -m pip install -r benchmarks/corank/requirements-cpu.txt
(cd results/corank && sha256sum -c corank-{lit,csf}-paper.tar.gz.sha256)
for tag in lit csf; do
    d="$WORK/corank/$tag"
    mkdir -p "$d"
    tar -xzf "results/corank/corank-$tag-paper.tar.gz" -C "$d"
    dataset=litsearch
    if [[ $tag == csf ]]; then dataset=csfcube; fi
    "$CPU" benchmarks/corank/score.py --dataset "$dataset" --prepared "$d/$tag" \
        --runs "$d/$tag-runs" --out "$d/rescored"
    for file in summary.json per_query.json; do
        diff -u "$d/$tag-scores/$file" "$d/rescored/$file"
    done
    cat "$d/$tag-paper-metadata/diagnostics.json"
done
```

Select a reproducible sample from **each** coarse stage. The command writes the raw replies and review fields as CSV. Inspect up to ten cases per stratum per dataset. For every sampled reply, record whether it is a valid short list, has invalid or duplicate IDs, violates the parser's expected delimiter, or shows another failure. Record the server finish reason independently; a length stop and a formatting failure can coincide.

```bash
"$CPU" - "$WORK" <<'PY'
import csv, json, random, sys
from pathlib import Path
from collections import defaultdict
root = Path(sys.argv[1]) / "corank"
with (root / "reply-review.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["dataset","qid","parsed","finish","stratum","response","review"])
    for tag in ("lit","csf"):
        groups = defaultdict(list)
        for file in sorted((root/tag/(tag+"-runs")/"coarse").glob("*.json")):
            r = json.loads(file.read_text())
            n = r["parsed"]
            group = ("zero" if n == 0 else "1-19" if n < 20 else "20+", r["finish_reason"])
            groups[group].append((file.stem,r))
        rng = random.Random(42)
        for group, rows in sorted(groups.items()):
            for qid,r in rng.sample(rows,min(10,len(rows))):
                writer.writerow([tag,qid,r["parsed"],r["finish_reason"],group[0],r["response"],""])
PY
```

Check the totals against **558/597** LitSearch and **49/50** CSFCube coarse replies with fewer than 20 promoted IDs. Only **16** and **5**, respectively, reached the length limit. A stratified review illustrates causes; population rates require coding all replies or weighting strata by their sizes. Generate the supplementary table below from the rescored runs. It adds the official input-order row for CSFCube and verifies that the fine pass preserves R@20.

```bash
PYTHONPATH="$KIT/../corank" "$CPU" - "$WORK/corank" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean
from score import cases_for, csf_metrics, ranking_eval, write_json

root = Path(sys.argv[1])
table = {}
for tag in ("lit", "csf"):
    rows = json.loads((root / tag / "rescored/summary.json").read_bytes())["means"]
    if tag == "lit":
        initial = rows["retrieval"]
    else:
        cases = cases_for("csfcube")
        scores = {c["qid"]: csf_metrics(c["candidates"], c["gold"]) for c in cases}
        folds = ranking_eval.facet2folds["all"]
        initial = {m: mean(mean(scores[q][m] for q in folds[f]) for f in ("fold1_test", "fold2_test"))
                   for m in ("R@20", "nDCG%@20")}
    assert rows["coarse"]["R@20"] == rows["CoRank"]["R@20"]
    table[tag] = {"starting_order": initial, "coarse": rows["coarse"], "final": rows["CoRank"]}
write_json(root / "stage-comparison.json", table)
print(json.dumps(table, indent=2))
PY
```

Scores are fractions. The CSFCube starting-order row should round to 0.2046 R@20 and 0.2528 nDCG%@20. Retain the original parser, reply-review CSV, diagnostics and stage comparison with the archived matched results.

## 7. Optional native CoRank fidelity check (CPU)

The authors' released **Contriever / Llama 8B final predictions** cover 256 native LitSearch queries. The input files are already in [corank-native/inputs](../../results/revision_study/corank-native/inputs/). They come from the newer combined archive in the [authors' Data & Results section](https://github.com/runchu-tian/CoRank#data--results).

1. In Windows PowerShell, change into the repository directory containing `benchmarks/`. Set the following variables. The temporary CPU environment was created for the verified local run.

```powershell
cd D:\Code\Articol_HRIA\repo
$d = 'results/revision_study/corank-native'
$py = "$env:TEMP/hria-corank-native-cpu/Scripts/python.exe"
```

2. On this workstation the interpreter and dependencies are already installed. On a fresh machine, create the environment with Python 3.12 and install the CPU evaluator:

```powershell
py -3.12 -m venv "$env:TEMP/hria-corank-native-cpu"
& $py -m pip install --upgrade pip
& $py -m pip install 'numpy==1.26.4' 'pytrec-eval-terrier==0.5.11'
```

3. If fetching fresh evidence, run `python -B benchmarks/revision_study/native_release.py --out "$d/inputs"`. This reads five ZIP members by HTTP byte range: the test judgments, the coarse and final prediction files, and their two metric summaries. With the saved inputs, proceed directly to the evaluator.

4. Run the pinned evaluator, compare the released summary, check coarse-to-final membership, and save the rerun separately:

```powershell
& $py -B benchmarks/corank/native_score.py --qrels "$d/inputs/test.tsv" --scores "$d/inputs/hirank_llama8_20_42_0.1_None_scores_contriever.json" --reported "$d/inputs/hirank_llama8_20_42_0.1_None_contriever.json" --coarse "$d/inputs/identifier_llama8_form3_50_42_0.1_None_scores_contriever.json" --out "$d/native-litsearch-rerun.json"
```

5. Compare the output with the [verified score record](../../results/revision_study/corank-native/native-litsearch.json). Expect 256 queries, exact agreement with the archived five-decimal metrics, **25.985% nDCG@10** and **31.211% Recall@10**. The paper-precision values are 26.0 and 31.2.

**Coarse-stage provenance.** The released Form 3 depth-50 and final depth-20 files have identical candidate pools, but only 9 of 256 queries retain the same top-20 membership. The published fine-stage implementation only promotes candidates from its input top 20. The archived depth-50 file therefore cannot establish the input used for this final run. We found no corresponding run log establishing that link. Report reproduction of the final scores from archived predictions. The manuscript's matched 597-query Qwen3 evaluation is a separate experiment.
