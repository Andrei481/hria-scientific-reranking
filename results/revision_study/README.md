# Matched supervision budgets for scientific reranking

The nine new GTE fits cover 10, 25 and 100 DORIS-MAE parent queries at seeds 42, 2026 and 3407. The zero-parent row uses each model's released checkpoint. The Llama values come from the retained budget-study rankings. Matching parents controls which in-domain queries each method sees. The two models have different prior training and receive different numbers of optimizer updates across budgets.

| Parent queries | LitSearch GTE R@20 | LitSearch GTE nDCG@20 | LitSearch Llama R@20 | LitSearch Llama nDCG@20 | CSFCube GTE R@20 | CSFCube GTE NDCG%20 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 78.59 | 62.41 | 66.33 | 47.25 | 54.39 | 58.60 |
| 10 | 78.77 | 62.68 | 75.68 | 60.26 | 55.15 | 60.41 |
| 25 | 79.00 | 62.84 | 76.26 | 60.79 | 55.24 | 60.57 |
| 100 | 79.11 | 62.73 | 76.71 | 60.09 | 61.47 | 61.54 |

Scores are percentages. LitSearch weights the 597 queries and the BM25, GRIT and Qwen3 pools equally. CSFCube weights its two official test folds equally. Its NDCG%20 endpoint uses the top 20 percent of each pool. Adapted scores average three seeds. The [full score table](budget_scores.csv) includes per-retriever scores, sample standard deviations across seeds, descriptive LitSearch R@5 and the additional Llama budgets of 50 and 75 parents.

## What changed between 25 and 100 parents

| Dataset and model | Endpoint | Change (pp) | Pointwise 95% CI (pp) | Holm-adjusted p |
|---|---|---:|---:|---:|
| LitSearch GTE | R@20 | +0.11 | −0.38 to +0.60 | 1.000 |
| LitSearch GTE | nDCG@20 | −0.11 | −0.59 to +0.36 | 1.000 |
| LitSearch Llama | R@20 | +0.44 | −0.30 to +1.18 | 0.254 |
| LitSearch Llama | nDCG@20 | −0.70 | −1.31 to −0.09 | 0.056 |
| CSFCube GTE | R@20 | +6.23 | +2.96 to +10.37 | 0.0002 |
| CSFCube GTE | NDCG%20 | +0.97 | +0.15 to +1.82 | 0.033 |

The LitSearch GTE contrast was specified in the study guide. The retained Llama contrast is exploratory. CSFCube is a secondary transfer analysis. For inference, average paired differences across the three seeds first and, on LitSearch, across retrievers within each query. Intervals use 10,000 bootstrap draws. Two-sided sign-flip tests use 10,000 draws and Holm adjustment over the two endpoints within each model and dataset. Resample LitSearch queries independently. For CSFCube, resample the 34 source papers, retaining all 50 associated facet cases across the original sample, and recompute each fold's mean before averaging the two folds in each bootstrap draw. Sign flips likewise operate on whole papers. Intervals describe evaluation-case uncertainty conditional on these three fitted seeds.

## Verification and reproduction

All nine archived splits matched splits reconstructed from the source supervision. The analyzer checked training metadata, recomputed ranking metrics against the retained judgments and verified candidate-pool membership. All 12 historical ranking files checked at the released and 100-parent seed-3407 endpoints matched after normalizing line endings. The archive contains manifests and evaluation outputs. The independent verification rescored saved rankings on CPU.

From the repository directory containing `benchmarks/`, with the study Python environment active, run the following in Bash.

```bash
archive=results/revision_study/gte-budget-results.tar.gz
unpacked=$(mktemp -d)
tar -xzf "$archive" -C "$unpacked" &&
python benchmarks/revision_study/analyze_budgets.py "$unpacked" results/revision_study
```

The archive SHA-256 is `c769d0d2f23053710ba7c2627da6a290a67e4642b05496d23b65c1335fd0f66c`. The [audit](budget_audit.json) contains run-level counts and unrounded inference results. The [LitSearch figure](litsearch_budget_curves.png) shows absolute scores and gains relative to the released checkpoints.
