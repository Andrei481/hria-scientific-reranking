# Run CoRank against the submitted scientific rerankers

**For the main CoRank baseline, run the authors' reranking code with the released `meta-llama/Llama-3.1-8B-Instruct` checkpoint for both passes.** CoRank supplies the ranking procedure. The checkpoint in `LLAMA_DIR` supplies the model weights. Here, “base” means the instruction-tuned checkpoint before your DORIS-MAE fine-tuning. Use this same choice for LitSearch and CSFCube.

On LitSearch, all rows start from the same ordered Qwen3-Embedding-8B top 100. Compare CoRank with the saved ordinary listwise row to evaluate the two procedures using the same backbone. Compare CoRank with the saved DORIS-MAE row to evaluate your submitted system against the external baseline. Keep the retrieval-only row to show what each reranker adds.

| LitSearch method | nDCG@10 | R@10 | nDCG@20 | R@20 |
|---|---:|---:|---:|---:|
| Retrieval order | 61.50 | 75.14 | 62.89 | 80.50 |
| Llama 3.1 8B, ordinary listwise prompt | 49.48 | 67.68 | 50.66 | 72.28 |
| Llama 3.1 8B, DORIS-MAE fine-tuning | 62.07 | 74.38 | 63.38 | 79.50 |
| Llama 3.1 8B, CoRank, 100 → 20 | 53.00 | 67.79 | 55.95 | 79.25 |

These are percentages for 597 queries. The software writes fractions. The comparison measures complete reranking procedures, including their prompts, decoding and prior supervision. The same-backbone design controls one important source of variation. [CoRank paper](https://doi.org/10.1145/3770855.3818844) · [Authors' small-model study](https://arxiv.org/html/2505.13757v2#S5.SS3.SSS4)

**Optional follow-up.** A separate **CoRank + DORIS-MAE-fine-tuned Llama** row would test whether your fine-tuning also helps under CoRank. Compare it directly with CoRank + released Llama using the same inputs, features and decoding settings. Record the fine-tuned checkpoint revision and use a separate ranking output directory. The run commands below produce the external baseline.

On CSFCube, the official equal-fold means across 50 cases were **0.3204 R@20** and **0.4180 nDCG%@20** for CoRank. The result bundles include both datasets' inputs, rankings, per-query scores and run settings. See the [archived results and CPU rescoring commands](../../results/corank/README.md).

## 1. Set up the Linux H200 VM

**Start with one allocated, idle H200 for the pilot.** A full H200 has 141 GB of GPU memory. The workflow loads Qwen3-8B for feature extraction, releases it, embeds with Contriever, then serves Llama-3.1-8B for ranking. Run these stages sequentially on one card. The benchmark uses pretrained weights throughout. Additional H200s are optional. [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)

From your SSH session, run `nvidia-smi -L` and `nvidia-smi` **inside the VM or job allocation** to see the devices, driver and available memory. For a long run, use a persistent terminal such as `tmux` or your scheduler. Put `CORANK_WORK` on a persistent filesystem that supports SQLite locking. It holds the feature cache and resumable rankings. Keep the same absolute paths when resuming.

Transfer the current project checkout to the VM, including `benchmarks/corank/vendor` and the saved baselines under `resources`. The CPU test command below exercises those files before you spend GPU time.

Run commands in Bash from the **repository root containing `article.pdf`** on Linux or WSL. The shared workspace has a populated official checkout in `benchmarks/corank/work/upstream`. On a fresh GPU host the commands below clone the authors' repository and select the experiment revision. In WSL use a Linux filesystem for the checkout because the release contains a filename ending in a space. You can also point `CORANK_SRC` at a populated `CoRank` checkout. With no override, the benchmark looks in `$CORANK_WORK/upstream`, then `CoRank` at the repository root, then the bundled upstream files. Each path uses the same hash-verified Llama class and helpers. [Official repository](https://github.com/runchu-tian/CoRank) · [Bundled source manifest](vendor/corank/SOURCE.json)

```bash
export KIT="$PWD/benchmarks/corank"
export CORANK_WORK="${CORANK_WORK:-$KIT/work}"  # Set this first to use a mounted data volume.
export CORANK_SRC="${CORANK_SRC:-$CORANK_WORK/upstream}"
mkdir -p "$CORANK_WORK"
if [[ ! -d "$CORANK_SRC/.git" ]]; then
    git clone --no-checkout https://github.com/runchu-tian/CoRank.git "$CORANK_SRC"
fi
git -C "$CORANK_SRC" checkout --detach 3217d8d8c99764360254e050dabea8c95e6447ae
git -C "$CORANK_SRC" remote get-url origin
git -C "$CORANK_SRC" rev-parse HEAD

python3.11 -m venv "$CORANK_WORK/cpu-env"
export CPU_PY="$CORANK_WORK/cpu-env/bin/python"
"$CPU_PY" -m pip install -r "$KIT/requirements-cpu.txt"
"$CPU_PY" -B -m unittest discover -s "$KIT" -p 'test_*.py'
```

Use a separate CUDA environment for Qwen extraction, Contriever and Llama serving. If the VM image already provides a working vLLM stack, set `GPU_PY` to that environment's Python and check it with the preflight below. It also needs `GPUtil`. For a fresh environment, the following commands use `uv` to select the PyTorch backend for the installed driver. If the default vLLM wheel needs a newer driver than the VM provides, use a compatible release and CUDA wheel from the vLLM installation guide. [vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)

```bash
# Fresh GPU environment only
python3.11 -m venv "$CORANK_WORK/gpu-env"
export GPU_PY="$CORANK_WORK/gpu-env/bin/python"
"$GPU_PY" -m pip install uv
"$CORANK_WORK/gpu-env/bin/uv" pip install --python "$GPU_PY" --torch-backend=auto -r "$KIT/requirements-gpu.txt"
```

Check CUDA and the device the **authors' Contriever wrapper** will choose before downloading the models. The wrapper takes an index from `GPUtil` (via `nvidia-smi`) and passes it directly to PyTorch. On a shared multi-GPU VM, a shell-only `CUDA_VISIBLE_DEVICES` mask can renumber the cards for PyTorch while `nvidia-smi` still reports host indices. The simplest setup is a job or container exposing one allocated H200 as device 0 to both tools. With several visible devices, verify the index-to-UUID mapping and that the selected GPU belongs to your allocation. Run the preflight in the same environment as extraction. [Upstream device selection](vendor/corank/src/api/embed_batched/contriver.py)

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.free,driver_version --format=csv
"$GPU_PY" - <<'PY'
import GPUtil
import torch
import vllm

assert torch.cuda.is_available(), "PyTorch cannot access CUDA in this environment"
print("vLLM", vllm.__version__, "PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i}  {p.name}  {getattr(p, 'uuid', 'UUID unavailable')}  {p.total_memory / 2**30:.1f} GiB")
chosen = GPUtil.getAvailable(order="memory", limit=1, maxMemory=0.9)
assert chosen, "Contriever would fall back to CPU. Check GPU visibility and load."
assert chosen[0] < torch.cuda.device_count(), "GPUtil's index is outside the visible CUDA device list"
print(f"Contriever would use cuda:{chosen[0]} ({torch.cuda.get_device_name(chosen[0])})")
PY
"$GPU_PY" -m pip freeze > "$CORANK_WORK/gpu-environment.txt"
nvidia-smi > "$CORANK_WORK/gpu-hardware.txt"
```

Resolve each model to a local immutable snapshot. Use Hugging Face credentials with access to the gated Llama model in the download shell. The commands below put the weights on the work volume unless you already set `HF_HUB_CACHE`. If your server already holds these snapshots, set the three model variables to those directories directly. If you know the original Llama checkpoint commit from the historical job, set `LLAMA_REVISION` to it before the download. [Llama](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) · [Qwen extractor](https://huggingface.co/Qwen/Qwen3-8B) · [Contriever](https://huggingface.co/facebook/contriever)

```bash
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CORANK_WORK/hf-hub}"
snapshot() {
    "$GPU_PY" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=["original/*","onnx/*","*.h5","*.msgpack"]))' "$1" "${2:-main}"
}
QWEN_DIR="$(snapshot Qwen/Qwen3-8B)" &&
CONTRIEVER_DIR="$(snapshot facebook/contriever)" &&
LLAMA_DIR="$(snapshot meta-llama/Llama-3.1-8B-Instruct "${LLAMA_REVISION:-main}")" &&
export QWEN_DIR CONTRIEVER_DIR LLAMA_DIR
```

Once all three snapshots are available, save the settings for the second shell and later restarts. For an existing Llama model directory with a custom name, set `LLAMA_REVISION` to the actual model commit. GPU visibility comes from each shell's allocation.

```bash
: "${QWEN_DIR:?missing Qwen snapshot}" "${CONTRIEVER_DIR:?missing Contriever snapshot}" "${LLAMA_DIR:?missing Llama snapshot}"
export LLAMA_REVISION="${LLAMA_REVISION:-$(basename "$LLAMA_DIR")}"
export FEATURE_BATCH="${FEATURE_BATCH:-32}" CORANK_PORT="${CORANK_PORT:-8000}" CORANK_CONTEXT="${CORANK_CONTEXT:-32768}"
printf 'Qwen %s\nContriever %s\nLlama %s\n' "$QWEN_DIR" "$CONTRIEVER_DIR" "$LLAMA_DIR" > "$CORANK_WORK/model-snapshots.txt"
# Save the non-secret settings for the second shell and later restarts.
for name in KIT CORANK_WORK CORANK_SRC CPU_PY GPU_PY QWEN_DIR CONTRIEVER_DIR LLAMA_DIR LLAMA_REVISION FEATURE_BATCH CORANK_PORT CORANK_CONTEXT; do
    printf 'export %s=%q\n' "$name" "${!name}"
done > "$CORANK_WORK/session.sh"
printf 'Run in the second shell: source %q\n' "$CORANK_WORK/session.sh"
```

## 2. Verify or prepare the inputs

The local `work/` directory is Git-ignored. Copy the prepared `work/lit` and `work/csf` directories into `$CORANK_WORK` on the VM. Alternatively, build them on a fresh checkout:

```bash
"$CPU_PY" -m pip install 'datasets==2.18.0' 'huggingface-hub==0.21.4' 'pyarrow>=14,<21'
"$CPU_PY" "$KIT/prepare.py" --dataset litsearch --out "$CORANK_WORK/lit"
"$CPU_PY" "$KIT/prepare.py" --dataset csfcube   --out "$CORANK_WORK/csf"
```

After copying or building the inputs, verify both cohorts and reproduce the reference rows:

```bash
"$CPU_PY" "$KIT/prepare.py" --dataset litsearch --out "$CORANK_WORK/lit" --verify
"$CPU_PY" "$KIT/prepare.py" --dataset csfcube   --out "$CORANK_WORK/csf" --verify
"$CPU_PY" "$KIT/score.py" --dataset litsearch --out "$CORANK_WORK/lit-baselines"
"$CPU_PY" "$KIT/score.py" --dataset csfcube   --out "$CORANK_WORK/csf-baselines"
```

LitSearch reads the title, abstract, and identifier from the pinned `corpus_clean` release. An offline alternative is `--corpus-jsonl FILE` with `corpusid`, `title`, and `abstract` fields. The default pool has **597 queries and 22,657 distinct candidates**. Documents use the same normalized 300-word title-and-abstract prefix as the article's listwise harness. CSFCube uses **50 query–facet cases, 34 source papers, and 4,174 distinct candidates**. Each prepared directory contains case IDs, ordered candidate IDs and qrels in `cases.jsonl`, exact model input texts in `corpus.jsonl`, and source and file hashes in `manifest.json`. The scorer uses qrels as relevance judgments. Feature selection and prompts use query and document text. [LitSearch dataset](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/9573fb284a1026c998df47024b888a163f0f0e25)

## 3. Optional check of the authors' archived result

The authors' Llama entry points in the checkout are `script/rerank/baseline/llama8_form3_50_10_contriever.sh` (coarse) and `script/rerank/baseline/llama8_hirank_10_contriever.sh` (fine). Running both from the checkout with the authors' data, feature/embedding files, Python environment and configured hosted Llama backend performs native inference. Rescoring archived predictions below checks the published number without fresh inference. Record which check you performed.

Steps 4–6 run the pinned authors' `Vanilla_llama8_Reranker.rerank()` twice. Its `identifier_llama8_form3_<pool size>` strategy selects features, formats the coarse prompt, parses Llama's reply and assigns scores. Its `hirank_llama8_20` strategy reads those exact scores and refines the shortlist using the prepared document texts. The harness supplies strictly decreasing initial scores to encode the saved input order, a SQLite-backed set of Contriever vectors, local Llama completions and per-query checkpoints. The CPU loader binds the local transport and the authors' prompt and index helpers without importing the unrelated hosted clients or GPU rankers.

The parity test runs the production path against an ordinary import of the authors' class on fixed replies and compares both prompts, coarse scores and final order. The ten-query GPU pilot exercises real generation. The LitSearch comparison changes the first-stage retriever, coarse depth, document inputs and serving backend from the authors' released Llama experiment. Keeping your Qwen3 top 100 and title-and-abstract inputs allows direct comparison with the saved rerankers. Contriever still selects the query-relevant document features. [Production runner](run.py) · [Parity test](test_upstream_parity.py)

Use the authors' **Data & Results** links to obtain `custom_litsearch/qrels/test.tsv` and the final Llama-8B scores. Pick the original **Contriever, Form 3, 50 → 20** run. The two released 8B scripts use coarse depth **50**, fine depth **20**, temperature **0.1**, and script seed **42**. The loader prefers a 200-candidate coarse file when several are available, so confirm the input file used by the archived fine run. Table 6 in the authors' manuscript reports **26.0 nDCG@10 and 31.2 R@10** for this native Llama configuration. [Data and logs](https://github.com/runchu-tian/CoRank#data--results) · [Coarse script](https://github.com/runchu-tian/CoRank/blob/3217d8d8c99764360254e050dabea8c95e6447ae/script/rerank/baseline/llama8_form3_50_10_contriever.sh) · [Fine script](https://github.com/runchu-tian/CoRank/blob/3217d8d8c99764360254e050dabea8c95e6447ae/script/rerank/baseline/llama8_hirank_10_contriever.sh)

```bash
# Set ARCHIVE to the unpacked author's release containing data/ and res/.
"$CPU_PY" -m pip install pytrec-eval-terrier
"$CPU_PY" "$KIT/native_score.py" --upstream "$CORANK_SRC" \
  --qrels "$ARCHIVE/data/beir/custom_litsearch/qrels/test.tsv" \
  --scores "$ARCHIVE/res/rerank/scores/custom_litsearch/hirank_llama8_20_42_0.1_None_scores_contriever.json"
```

If the archive uses a different directory layout, locate the final `hirank_llama8` score JSON and its matching qrels. Record the two printed hashes, number of queries, and any discrepancy. This step verifies an archived author result. The following experiment supplies your Qwen3 retrieval pools and generates new rankings.

## 4. Run ten LitSearch queries end to end

In the configured shell, extract compact features with Qwen3-8B, then embed the sections, keywords and query strings with Contriever. The wrapper runs these as separate processes so GPU memory is released between models. It calls the authors' category/topic, section and keyword extractors. It caches analyses and vectors in `work/lit.sqlite`. On restarts, completed items are reused.

```bash
bash "$KIT/matched.sh" features litsearch 10
```

Optional archive reuse: if you have upstream document analyses, import them **before** extraction. The matcher checks both paper ID and exact text used by the extractor. Zero matches is a valid outcome because document formatting and truncation can differ. The extraction command fills the gaps. The same cache can be extended from pilot to full.

```bash
"$CPU_PY" "$KIT/features.py" import --prepared "$CORANK_WORK/lit" \
  --cache "$CORANK_WORK/lit.sqlite" --upstream "$CORANK_SRC" \
  --archive-corpus "$ARCHIVE/data/beir/custom_litsearch/corpus.jsonl" \
  --archive-analysis "$ARCHIVE/data/beir/custom_litsearch/analysis_contriever.jsonl"
```

Start the Llama server in a second shell on the **same VM and network namespace** as the ranking client. Source the session file printed in step 1 (the command below shows the default path). Keep the server on loopback. Once it is ready, run inference and score the pilot in the first shell.

```bash
# Second shell
source benchmarks/corank/work/session.sh
bash "$KIT/matched.sh" serve
```

```bash
# First shell. The models response should list corank-llama8.
curl -fsS --retry 60 --retry-connrefused --retry-delay 5 "http://127.0.0.1:$CORANK_PORT/v1/models" &&
bash "$KIT/matched.sh" rank  litsearch 10 &&
bash "$KIT/matched.sh" score litsearch 10
```

Inspect `work/lit-runs/coarse/lit-0000.json` and `work/lit-runs/lit-0000.json`. Each stage saves raw model output, valid index count, timing and any token counts supplied by the server. CoRank numbers documents from **zero**. Partial outputs promote valid indices and retain the prior order for the rest. A malformed model answer results in zero promotions and is counted in the report. An HTTP failure stops the run and preserves completed calls. Check the first ten cases for sensible completions and context-length failures before increasing the workload. Use all 597 queries for the reported comparison.

## 5. Finish LitSearch

Before scaling up, inspect `finish_reason` and `parsed` in the coarse checkpoints. A `length` finish means generation reached the output limit. If fewer than 20 distinct valid IDs were parsed, the remaining shortlist slots come from the input order. Report the frequency of each condition from the checkpoints for the full run.

On a single GPU, stop the pilot Llama server before extending feature extraction. Start it again after features finish. Use the same model snapshots, decoding settings, caches, and output directory. Set `FEATURE_BATCH` before the first extraction if you need a smaller Qwen batch. The run manifest records the configuration and the runner rejects incompatible reuse. Run a single writer per cache or ranking directory.

**If you have two allocated H200s**, you can keep Llama serving on one while the other prepares features. Give the feature process an isolated GPU allocation as described in step 1. In the serving shell, select the other allocated GPU when launching vLLM (for example, `CUDA_VISIBLE_DEVICES=GPU-… bash "$KIT/matched.sh" serve`, substituting its full UUID). Leave the server running across the pilot and full run, and start ranking each dataset after its feature command finishes. Keep the wrapper's 32,768-token server context and the ranker's 500-token output limit for comparable results.

```bash
# First shell. On one H200, stop the pilot server in the second shell first.
bash "$KIT/matched.sh" features litsearch
```

```bash
# Second shell, if the server was stopped
bash "$KIT/matched.sh" serve
```

```bash
# First shell
curl -fsS --retry 60 --retry-connrefused --retry-delay 5 "http://127.0.0.1:$CORANK_PORT/v1/models" &&
bash "$KIT/matched.sh" rank  litsearch &&
bash "$KIT/matched.sh" score litsearch
```

For each query the coarse stage chooses the section with highest Contriever cosine similarity and up to five keywords, using CoRank's Form 3 representation. Unadapted Llama ranks the 100 compact representations. It then reranks the top 20 using the prepared document texts. Positions 21–100 retain their coarse order. The runner explicitly reads the saved coarse output for each query. Completed queries are skipped on restart, including the coarse call if only the fine call failed. [Authors' Form 3 implementation](https://github.com/runchu-tian/CoRank/blob/3217d8d8c99764360254e050dabea8c95e6447ae/src/reranker/vanilla_llama8_reranker.py)

Read **`work/lit-scores/summary.json`** for the table and **`per_query.json`** for individual scores. The scorer checks query identity, ordered input IDs, gold labels against the saved LitSearch runs, complete permutations, and the unchanged fine-stage tail. Coarse and final R@20 must agree. It computes **fine-tuned Llama minus CoRank** with 10,000 paired bootstrap replicates, a two-sided paired sign-flip test, and Holm adjustment over the two primary endpoints of this new contrast. The top-10 columns connect the result to the CoRank paper. For latency and parsing, report the counts and mean in the same summary. Separate extraction and embedding wall times are available in the SQLite `timings` table.

To retrieve offline processing times, run the following after feature generation. These totals cover timed extraction and embedding batches. They exclude model loading. Online timing covers the local completion requests.

```bash
"$CPU_PY" - "$CORANK_WORK/lit.sqlite" <<'PY'
import sqlite3
import sys
with sqlite3.connect(sys.argv[1]) as db:
    for row in db.execute("SELECT stage, SUM(items), ROUND(SUM(seconds)/3600, 3) FROM timings GROUP BY stage"):
        print(*row)
PY
```

## 6. Run CSFCube and collect the submission materials

Use the same workflow with `csfcube` as the dataset. The first prepared case has 237 candidates. Pilot it with `features csfcube 1`, `rank csfcube 1`, and `score csfcube 1` using the wrapper and server sequence in step 4. Check its coarse output for truncation and the number of valid IDs before extending to all 50 cases. On a single GPU, stop the pilot server before extending feature generation.

```bash
bash "$KIT/matched.sh" features csfcube
# Start the server in the second shell as in step 4.
bash "$KIT/matched.sh" rank  csfcube
bash "$KIT/matched.sh" score csfcube
"$CPU_PY" resources/CSFCube/eval_scripts/ranking_eval.py eval_pool_ranking \
  --gold_path resources/CSFCube --ranked_path "$CORANK_WORK/csf-scores" --experiment corank --facet all
```

CSFCube coarse-ranks the entire released facet pool (**88–253 papers**), then refines 20. Preparation matches the retained generative notebook: the query uses its title and the Python string representation of its abstract sentence list, and candidate texts use the corresponding whitespace-normalized representation. The facet identifies the pool and judgments and is omitted from the prompt. Scoring uses official grades, a relevance threshold of 2 for R@20, and **nDCG%@20** over the top 20 percent of each pool. Summary table values are equal-fold test means. Paired inference pools the 50 cases and resamples or sign-flips by the 34 query papers. The submitted fine-tuned Llama reference row is **0.3742 R@20 and 0.3739 nDCG%@20**. [Retained evaluation notebook](../../resources/CSFCube/csfcube_eval.ipynb) · [Official evaluator](../../resources/CSFCube/eval_scripts/ranking_eval.py)

The two CSFCube test folds contain 26 and 24 cases. Label the interval in `FT_minus_CoRank_pooled` as an interval for the pooled per-case difference. An interval for the difference between the displayed table means requires equal fold weights in the uncertainty calculation.

For the submission, retain both preparation manifests, `run.json`, the raw stage outputs, the score directories, the feature-cache timing totals, snapshot paths and environment files. Label the new LitSearch row **CoRank / Llama-3.1-8B-Instruct / Qwen3 top 100 / 20-document refinement / title and abstract**. Record local vLLM serving, temperature 0.1, top-p 0.95 and 500 output tokens. The ranker receives seed 42. The completion request omits the seed, matching the authors' hosted Llama client. Report native replication and matched-pool measurements separately. The retained Llama rows use their historical inference settings.
