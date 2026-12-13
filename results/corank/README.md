# Matched CoRank results

The [LitSearch archive](corank-lit-paper.tar.gz) contains all 597 queries and the [CSFCube archive](corank-csf-paper.tar.gz) contains all 50 query–facet cases. Each archive includes the ordered candidate pools and texts, raw coarse and fine replies, rankings, per-query metrics, historical baseline scores, paired statistics and a snapshot of the benchmark code. The CSFCube bundle also contains the official evaluator output and per-case CSV.

## Reproduce the scores from the archived rankings

Run in Bash from the repository root with the benchmark's CPU dependencies installed. Set `CPU_PY` to that environment's Python if needed. The commands verify both downloads, unpack them in a fresh directory, and recompute the full comparison using the repository's retained baseline data.

```bash
set -e
(cd results/corank && sha256sum -c corank-lit-paper.tar.gz.sha256 corank-csf-paper.tar.gz.sha256)
work=$(mktemp -d)
for tag in lit csf; do tar -xzf "results/corank/corank-$tag-paper.tar.gz" -C "$work"; done
for dataset in litsearch csfcube; do
    tag=lit
    if [[ "$dataset" == csfcube ]]; then tag=csf; fi
    "${CPU_PY:-python}" benchmarks/corank/score.py --dataset "$dataset" \
        --prepared "$work/$tag" --runs "$work/$tag-runs" --out "$work/$tag-rescored"
done
```

Compare each recomputed `summary.json` and `per_query.json` to the corresponding files in `lit-scores/` or `csf-scores/`. CSFCube's displayed scores weight the two test folds equally. Its paired intervals pool cases and cluster by source paper.

## Reproduce the inference setup

Follow the [experiment guide](../../benchmarks/corank/README.md) for preparation, feature extraction, embedding and serving. The archives record the model revisions in `model-snapshots.txt`, ranker settings in each `*-runs/run.json`, and the hardware, installed packages, per-case parsing counts, extracted document features and offline processing times under `*-paper-metadata/`. Fetch model weights at the recorded revisions for fresh inference. Serving paths in the run records describe the original VM.

The LitSearch archive contains `recover_lit_keywords.py` and `lit-keyword-exceptions.json`. Two papers retained the authors' keyword failure marker after five extraction retries. Both remained in their original pools. The [VM helper](../../benchmarks/corank/paper-run.sh) records the single-GPU CSFCube workflow and archive commands. Exact raw replies from both experiments are preserved for rescoring independently of generation variability.
