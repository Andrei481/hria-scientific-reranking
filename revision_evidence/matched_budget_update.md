# Matched parent-query budgets and related work

This report compares the two PDFs and the source bundle present at the start of this edit with the rebuilt article and supplement. The [exact line-by-line diff](../revised_sources/matched_budget_update.diff) shows every insertion and deletion in the two manuscripts and bibliography. The [pre-edit Overleaf archive](before_matched_budget_update.zip) preserves the comparison baseline. The [updated Overleaf archive](../revised_sources.zip) contains both clean entry points, their compiled bibliographies, all figure assets, and the latest diff.

| Edit | Where to read it | Direct evidence |
|---|---|---|
| Clarified that the 4,494 training lists are correlated and counted the human-authored parent queries separately | Abstract, p. 1, and §5.2, p. 12 | All three 100-parent manifests have 1,498 eligible aspects and 4,494 lists. The training construction in §3.3 produces three candidate pools per retained aspect. [Full-budget run counts](../results/revision_study/budget_audit.json#L56), [construction in the manuscript](../revised_sources/article.tex#L279) |
| Added a paragraph relating training-data quantity and compact reranking to this study | §2, pp. 3–4, references 20–21 | See the claim-by-claim comparison below. [New paragraph](../revised_sources/article.tex#L176), [both BibTeX entries](../revised_sources/references.bib#L280) |
| Replaced the Llama-only main figure with two LitSearch learning curves and a paired cross-benchmark comparison for GTE | Figure 2, p. 12, and interpretation on pp. 12–13 | Panels A and B use the `retriever mean` rows of the score CSV. Panel C uses the two paired Recall@20 records in the JSON audit. The numerical reconstruction below identifies every plotted value. [Scores](../results/revision_study/budget_scores.csv), [paired contrasts](../results/revision_study/budget_audit.json#L100), [figure-generation code](../benchmarks/revision_study/plot_manuscript_budget.py) |
| Retained the original Llama plot and its caption | Figure S4, supplement p. 27 | Both the previous main figure and the current supplementary figure embed the same file, `Fig2.pdf`. Its three panels index the same fits by parent count, aspect count, and optimizer steps. The new main figure uses `Fig2_matched.pdf`. [Supplement source](../revised_sources/article_supplement.tex#L1807), [pre-edit sources](before_matched_budget_update.zip) |
| Condensed the descriptive GPT-4o comparison to one paragraph and moved its complete table, weighting, and qualifications to the supplement | Article §5.7, p. 16, and supplement §S16, pp. 21–23, Table S22 | The previous Table 10 and current Table S22 have identical LaTeX table bodies, including all numeric cells. The short comparison is verified below. [New main paragraph](../revised_sources/article.tex#L930), [relocated full comparison](../revised_sources/article_supplement.tex#L1538) |
| Changed the journal line on the supplement cover from *Knowledge and Information Systems* to *Journal of Intelligent Information Systems* | Supplement p. 1 | JIIS was the venue inferred from the latest submission discussion. Its supplementary-file instructions ask for the journal name. [Cover source](../revised_sources/article_supplement.tex#L45), [JIIS guidelines, Supplementary Information → Submission](https://link.springer.com/journal/10844/submission-guidelines) |
| Updated the table references affected by the move | Supplement §§S11, S16–S18 | Moving old main Table 10 makes the main compact CSFCube comparison Table 15 (formerly 16). Inserting the GPT-4o table as S22 moves the old S22–S24 to S23–S25. The two-model LitSearch figure remains S3. [Updated cross-document reference](../revised_sources/article_supplement.tex#L1158), [new paired budget table S25](../revised_sources/article_supplement.tex#L1804) |

## What supports the new literature paragraph

| Manuscript claim | Exact evidence |
|---|---|
| Rank-Without-GPT varied the amount of MS MARCO training data and found little gain from doubling the largest two budgets | Zhang et al., §4.2 (printed p. 238), specify 2,000, 5,000, 10,000, and 20,000 training queries. Figure 3 and the adjoining text (pp. 240–241) give 20 passages per query and 40, 16, 8, and 4 epochs respectively. Each condition therefore presents 80,000 query lists in total. The authors report a marginal gain on TREC DL19 and no gain on DL20 when moving from 10,000 to 20,000. [Full text, Fig. 3 and discussion](https://cs.uwaterloo.ca/~jimmylin/publications/978-3-031-88711-6_15.pdf#page=9), [publication record and DOI](https://link.springer.com/chapter/10.1007/978-3-031-88711-6_15) |
| Abdallah et al. compared LLM and lightweight rerankers and examined query novelty and training-data overlap | Their abstract describes 22 methods and 40 variants, comparisons on established benchmarks and a collection designed around unseen queries, and an analysis of overlap with training data. The manuscript attributes the comparison and those evaluation questions to them. [ACL Anthology abstract and bibliographic record](https://aclanthology.org/2025.findings-emnlp.305/) |
| This study matches Llama and GTE on the scientific parent queries and examines transfer to two query forms | For each of three seeds, both models use the same parent selection at 10, 25, and 100. LitSearch supplies research questions. CSFCube supplies query papers with facet-specific judgments. Both models have LitSearch budget curves, and only GTE has a CSFCube budget curve. The split audit recovered all nine GTE selections. [Study design and counts](../results/revision_study/README.md), [split-matching code](../benchmarks/revision_study/prepare.py), [nine recovered selections](../results/revision_study/budget_audit.json#L85) |

## What supports Figure 2 and its interpretation

Panels A and B use the following percentages. Each adapted cell is the mean ± one sample standard deviation across seeds 42, 2026, and 3407, rounded here to two decimals. The plot uses full precision. Zero parents is one released checkpoint for each model, and GTE starts from ranking-pretrained weights. LitSearch averages over the 597 queries and the BM25, GRIT, and Qwen3 pools. The CSV also records the 50- and 75-parent Llama runs. [Exact means and seed SDs](../results/revision_study/budget_scores.csv), [aggregation code](../benchmarks/revision_study/analyze_budgets.py#L185), [GTE checkpoint](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base/tree/204bdd4d405882a9e8ca9452c223fc49f02e8451)

| Parent queries | Llama R@20 | GTE R@20 | Llama nDCG@20 | GTE nDCG@20 |
|---:|---:|---:|---:|---:|
| 0 | 66.33 | 78.59 | 47.25 | 62.41 |
| 10 | 75.68 ± 0.32 | 78.77 ± 0.20 | 60.26 ± 0.51 | 62.68 ± 0.11 |
| 25 | 76.26 ± 0.25 | 79.00 ± 0.16 | 60.79 ± 0.21 | 62.84 ± 0.04 |
| 50 | 75.83 ± 0.17 | — | 60.02 ± 0.55 | — |
| 75 | 76.27 ± 0.50 | — | 59.79 ± 0.47 | — |
| 100 | 76.71 ± 0.06 | 79.11 ± 0.07 | 60.09 ± 0.08 | 62.73 ± 0.02 |

For Llama, subtracting unrounded means gives +0.440474 percentage points for R@20 at 100 versus 25. At 25 versus 100, R@5 gains 1.026739 points (65.594640 − 64.567901) and nDCG@20 gains 0.695043 points (60.786393 − 60.091350). The 10-parent scores already capture most of the change from zero. These observations describe the tested budgets and three fitted seeds. [Scores by model, budget and metric](../results/revision_study/budget_scores.csv)

Panel C uses the following unrounded paired records. The JSON stores proportions. Multiplying the effect and interval endpoints by 100 gives the percentage points printed in §5.2.

| Dataset and JSON record | Delta | Lower 95% bound | Upper 95% bound | Displayed difference and pointwise 95% CI |
|---|---:|---:|---:|---|
| LitSearch, `litsearch_100_minus_25.GTE[0]` | 0.0010546559960295304 | −0.0037843538681059624 | 0.005986723742167628 | +0.11 [−0.38, +0.60] pp |
| CSFCube, `csfcube_gte_100_minus_25[0]` | 0.06227473658029213 | 0.029620848928427774 | 0.10369062541192753 | +6.23 [+2.96, +10.37] pp |

The figure uses pointwise bootstrap intervals over evaluation cases, conditional on the three fits at each budget. For LitSearch, the procedure averages the paired differences across seeds and retrievers within each query, then resamples 597 queries. For CSFCube it averages across seeds within case, resamples 34 source papers with their facets, and recomputes the equal-weight means of the two test folds. The protocol specifies the LitSearch GTE contrast and identifies CSFCube as secondary. [Exact JSON records](../results/revision_study/budget_audit.json), [resampling implementation](../benchmarks/revision_study/analyze_budgets.py#L69), [written comparison protocol, step 5](../benchmarks/revision_study/README.md)

## What supports the shortened GPT-4o comparison

| Metric on the GritLM retriever family | Local Gemma 3 27B FT | Published GPT-4o reference |
|---|---:|---:|
| Broad R@20 | 73.0215% → 73.0% | 75.3% |
| Specific R@5 | 75.7919% → 75.8% | 79.2% |
| Specific R@20 | 86.1991% → 86.2% | (231 × 79.9 + 211 × 92.4) / 442 = 85.8672% → 85.9% |

The local values are the `broad_avg` and `specific_avg` fields of the primary Gemma checkpoint's (k=100) evaluation. Ajith et al., Table 3, supply the GPT-4o **reranking** row. Specific R@20 is reconstructed from the two published, rounded Specific R@20 values, weighted by the two subset sizes. The paper retains the qualification that this is a descriptive comparison using published aggregates. [Gemma metrics](../resources/LitSearch/results/reranking/gemma3_27b/FT/k_100/LitSearch.title_abstract.grit.reranked.metrics.json#L46), [LitSearch paper, Table 3](https://aclanthology.org/2024.emnlp-main.840.pdf#page=5)

## Verification

Re-running the budget analyzer on the saved rankings reproduced the archived score CSV byte for byte and the full JSON audit field for field. Both clean and both marked-up LaTeX entry points compiled. The clean article has 25 pages and the supplement has 29. The current patch, applied to the pre-edit sources, reconstructs all three edited text files. The archive's figure and text files match the working sources. [Analysis script](../benchmarks/revision_study/analyze_budgets.py), [full diff](../revised_sources/matched_budget_update.diff)

| Artifact | SHA-256 before this edit | SHA-256 after this edit |
|---|---|---|
| Article PDF | `4b6c7293e5e124e5f83a080a9f5e247ba5e6ec54ce91b5984c8bf60fa5e92b70` | `5d5cc57aa6c5ab13459808c9d555d8bc2609fb21868039e71804f773cdebf942` |
| Supplement PDF | `44b972c786b5146130483d5d5586ac66204099a6f56fbc5d4a24ead59ef9b36d` | `f712411d80e7fd27b3eb406200259f372894880689099911d2ffe9a193095b07` |
| Overleaf source ZIP | `0593bee628871fa606fe5e6c1857d929cdfb92d3758275a8dd34140961b8351d` | `bb35d95b88454c28d741a9deb7f12b3c12992691ef6ffe6a9d24458bf88cff4a` |
