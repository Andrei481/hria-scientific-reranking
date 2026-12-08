# Run CoRank against the submitted scientific rerankers

Start with **LitSearch, Qwen3-Embedding-8B retrieval, and Llama-3.1-8B-Instruct reranking**. The first stage supplies the same ordered 100 paper IDs to each method. The new row runs the unadapted Llama with CoRank's query-conditioned document features. The ordinary Llama and DORIS-MAE-fine-tuned Llama rows come from saved primary-cohort runs. No fine-tuning or retrieval job is needed.

| LitSearch method | nDCG@10 | R@10 | nDCG@20 | R@20 |
|---|---:|---:|---:|---:|
| Retrieval order | 61.50 | 75.14 | 62.89 | 80.50 |
| Llama 3.1 8B, ordinary listwise prompt | 49.48 | 67.68 | 50.66 | 72.28 |
| Llama 3.1 8B, DORIS-MAE fine-tuning | 62.07 | 74.38 | 63.38 | 79.50 |
| Llama 3.1 8B, CoRank, 100 → 20 | pending | pending | pending | pending |

These are percentages for 597 queries. The software writes fractions. The comparison measures complete reranking procedures, including their prompts, decoding and prior supervision. The same-backbone design controls one important source of variation. [CoRank paper](https://doi.org/10.1145/3770855.3818844) · [Authors' small-model study](https://arxiv.org/html/2505.13757v2#S5.SS3.SSS4)

## 1. Set up the GPU host

Run commands in Bash from the **repository root containing `article.pdf`** on Linux or WSL. Use the official CoRank checkout for the paper comparison. The shared workspace already has it in `work/upstream`. On a fresh GPU host the commands below clone the authors' repository and select the experiment revision. In WSL use a Linux filesystem for the upstream checkout because the release contains a filename ending in a space. For offline use the kit also includes the upstream modules needed by the matched adapter. [Official repository](https://github.com/runchu-tian/CoRank) · [Bundled source manifest](vendor/corank/SOURCE.json)

```bash
export KIT="$PWD/benchmarks/corank"
export CORANK_WORK="$KIT/work"
export CORANK_SRC="$CORANK_WORK/upstream"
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

Use a separate CUDA environment for Qwen feature extraction and Llama serving. If you already have a working vLLM installation for these models, point `GPU_PY` at its Python. Otherwise create a Linux virtual environment and install the vLLM build compatible with your GPU and driver using the installation instructions. The remaining packages support the upstream Contriever wrapper and model snapshots. [vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)

```bash
# Example for a host supported by the default CUDA wheel
python3.11 -m venv "$CORANK_WORK/gpu-env"
export GPU_PY="$CORANK_WORK/gpu-env/bin/python"
"$GPU_PY" -m pip install -r "$KIT/requirements-gpu.txt"
"$GPU_PY" -c 'import torch,vllm,GPUtil; print(vllm.__version__, torch.cuda.get_device_name(0))'
"$GPU_PY" -m pip freeze > "$CORANK_WORK/gpu-environment.txt"
nvidia-smi > "$CORANK_WORK/gpu-hardware.txt"
```

Resolve each model to a local immutable snapshot. The following commands download weights and preserve the exact revision in the snapshot path. If your server already holds these snapshots, set the three variables to those directories directly. Use your existing Hugging Face access for the gated Llama weights. Prefer the original Llama base revision if it is available from the historical job. Record any difference. [Llama](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) · [Qwen extractor](https://huggingface.co/Qwen/Qwen3-8B) · [Contriever](https://huggingface.co/facebook/contriever)

```bash
snapshot() {
    "$GPU_PY" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], ignore_patterns=["original/*","onnx/*","*.h5","*.msgpack"]))' "$1"
}
export QWEN_DIR="$(snapshot Qwen/Qwen3-8B)"
export CONTRIEVER_DIR="$(snapshot facebook/contriever)"
export LLAMA_DIR="$(snapshot meta-llama/Llama-3.1-8B-Instruct)"
export LLAMA_REVISION="$(basename "$LLAMA_DIR")"
printf 'Qwen %s\nContriever %s\nLlama %s\n' "$QWEN_DIR" "$CONTRIEVER_DIR" "$LLAMA_DIR" > "$CORANK_WORK/model-snapshots.txt"
# Save the non-secret settings for the second shell and later restarts.
for name in KIT CORANK_WORK CORANK_SRC CPU_PY GPU_PY QWEN_DIR CONTRIEVER_DIR LLAMA_DIR LLAMA_REVISION; do
    printf 'export %s=%q\n' "$name" "${!name}"
done > "$CORANK_WORK/session.sh"
```

## 2. Verify or prepare the inputs

The shared workspace already has prepared inputs in `work/lit` and `work/csf`. Copy those two directories to the corresponding location on the GPU host, or rebuild them on a fresh checkout. The local `work/` directory is Git-ignored. Run the following to verify copied inputs and reproduce the reference rows:

```bash
"$CPU_PY" "$KIT/prepare.py" --dataset litsearch --out "$CORANK_WORK/lit" --verify
"$CPU_PY" "$KIT/prepare.py" --dataset csfcube   --out "$CORANK_WORK/csf" --verify
"$CPU_PY" "$KIT/score.py" --dataset litsearch --out "$CORANK_WORK/lit-baselines"
"$CPU_PY" "$KIT/score.py" --dataset csfcube   --out "$CORANK_WORK/csf-baselines"
```

On a fresh checkout **without the prepared inputs**, build them before verification:

```bash
"$CPU_PY" -m pip install 'datasets==2.18.0' 'huggingface-hub==0.21.4' 'pyarrow>=14,<21'
"$CPU_PY" "$KIT/prepare.py" --dataset litsearch --out "$CORANK_WORK/lit"
"$CPU_PY" "$KIT/prepare.py" --dataset csfcube   --out "$CORANK_WORK/csf"
```

LitSearch reads the title, abstract, and identifier from the pinned `corpus_clean` release. An offline alternative is `--corpus-jsonl FILE` with `corpusid`, `title`, and `abstract` fields. The default pool has **597 queries and 22,657 distinct candidates**. Documents use the same normalized 300-word title-and-abstract prefix as the article's listwise harness. CSFCube uses **50 query–facet cases, 34 source papers, and 4,174 distinct candidates**. Each prepared directory contains case IDs, ordered candidate IDs and qrels in `cases.jsonl`, exact model input texts in `corpus.jsonl`, and source and file hashes in `manifest.json`. The scorer uses qrels as relevance judgments. Feature selection and prompts use query and document text. [LitSearch dataset](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/9573fb284a1026c998df47024b888a163f0f0e25)

## 3. Check the original protocol before interpreting the matched experiment

The authors' Llama entry points in the checkout are `script/rerank/baseline/llama8_form3_50_10_contriever.sh` (coarse) and `script/rerank/baseline/llama8_hirank_10_contriever.sh` (fine). Running both from the checkout with the authors' data, feature/embedding files, Python environment and configured hosted Llama backend performs native inference. Rescoring archived predictions below checks the published number without fresh inference. Record which check you performed.

The matched adapter in steps 4–6 takes its feature extraction and ranking prompt from the pinned source. It supplies your candidate IDs, performs query-conditioned Form 3 selection, serves Llama locally and saves resumable rankings. The CPU parity test runs the official Llama class from the clone and compares both stage prompts and final paper ordering against the adapter using identical fixed model responses. A passing fixture checks the implementation on that example. The ten-query GPU pilot measures behavior with actual generation.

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

Start the Llama server in a second shell from the repository root. Wait for the server to become ready. Back in the first shell, run inference and score the pilot.

```bash
# Second shell
source benchmarks/corank/work/session.sh
bash "$KIT/matched.sh" serve

# First shell
curl -fsS "http://127.0.0.1:${CORANK_PORT:-8000}/v1/models"
bash "$KIT/matched.sh" rank  litsearch 10
bash "$KIT/matched.sh" score litsearch 10
```

Inspect `work/lit-runs/coarse/lit-0000.json` and `work/lit-runs/lit-0000.json`. Each stage saves raw model output, valid index count, timing and any token counts supplied by the server. CoRank numbers documents from **zero**. Partial outputs promote valid indices and retain the prior order for the rest. A malformed model answer results in zero promotions and is counted in the report. An HTTP failure stops the run and preserves completed calls. Check the first ten cases for sensible completions and context-length failures before increasing the workload. Use all 597 queries for the reported comparison.

## 5. Finish LitSearch

On a single GPU, stop the pilot Llama server before extending feature extraction. Start it again after features finish. Use the same model snapshots, decoding settings, caches, and output directory. Set `FEATURE_BATCH` before the first extraction if you need a smaller Qwen batch. The run manifest records the configuration and the runner rejects incompatible reuse. Run a single writer per cache or ranking directory.

```bash
# First shell, after stopping the pilot server
bash "$KIT/matched.sh" features litsearch
# Second shell
bash "$KIT/matched.sh" serve
# First shell, after server readiness
bash "$KIT/matched.sh" rank  litsearch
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

Use the same workflow with `csfcube` as the dataset. On a single GPU, complete feature generation before serving Llama.

```bash
bash "$KIT/matched.sh" features csfcube
# Start the server in the second shell as in step 4.
bash "$KIT/matched.sh" rank  csfcube
bash "$KIT/matched.sh" score csfcube
"$CPU_PY" resources/CSFCube/eval_scripts/ranking_eval.py eval_pool_ranking \
  --gold_path resources/CSFCube --ranked_path "$CORANK_WORK/csf-scores" --experiment corank --facet all
```

CSFCube coarse-ranks the entire released facet pool (**88–253 papers**), then refines 20. Preparation matches the retained generative notebook: the query uses its title and the Python string representation of its abstract sentence list, and candidate texts use the corresponding whitespace-normalized representation. The facet identifies the pool and judgments and is omitted from the prompt. Scoring uses official grades, a relevance threshold of 2 for R@20, and **nDCG%@20** over the top 20 percent of each pool. Summary table values are equal-fold test means. Paired inference pools the 50 cases and resamples or sign-flips by the 34 query papers. The submitted fine-tuned Llama reference row is **0.3742 R@20 and 0.3739 nDCG%@20**. [Retained evaluation notebook](../../resources/CSFCube/csfcube_eval.ipynb) · [Official evaluator](../../resources/CSFCube/eval_scripts/ranking_eval.py)

For the submission, retain both preparation manifests, `run.json`, the raw stage outputs, the score directories, the feature-cache timing totals, snapshot paths and environment files. Label the new LitSearch row **CoRank / Llama-3.1-8B-Instruct / Qwen3 top 100 / 20-document refinement / title and abstract**. Record local vLLM serving, temperature 0.1, top-p 0.95, 500 output tokens, and the explicit server seed 42. The authors' released hosted client accepts a seed at its wrapper but omits it from the actual completion request. Report native replication and matched-pool measurements separately. The retained Llama rows use their historical inference settings.
