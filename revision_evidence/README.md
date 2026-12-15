# Evidence for the scientific reranking manuscript revision

The [matched-budget and JIIS update](matched_budget_update.md) documents the current article, supplement, exact source diff, and evidence for each change. The reports below describe the preceding KAIS revision. Their line numbers, figure and table identifiers, and artifact hashes refer to the [archived pre-update source bundle](before_matched_budget_update.zip).

This report set audits the change from [the original source archive](../original_sources.zip) to [the archived KAIS revision](before_matched_budget_update.zip) on branch `new_article_version` in the working tree based on `a4c9196e104049b36479c413fa4930f33c5ea645`. All 297 added lines in the 18 source diff hunks are assigned once across 15 article reports, nine supplement reports and four reference reports. Each report includes the exact new text, its revised line numbers and the specific evidence. [Archive, figures and generated Overleaf files](P01.md) covers the packaging changes.

The main article restores the original Figure 2, its caption, the four Llama budget differences, the title answer, and the original cohort and training qualifications. The two-model plot is now Figure S3. The abstract adds the transfer comparisons while keeping the original motivation, budget findings, audit, controls, and closing sentence. The exact source differences are in [the Overleaf diff](../revised_sources/manuscript_changes.diff).

## Findings

- **Numerical results.** CPU rescoring reproduced the GTE budget CSV and audit, matched CoRank summaries and per-case scores, and the OpenScholar summary and per-query scores. The newly displayed numeric cells in Tables 9, 15, S22, S23 and S24 agree at manuscript precision. [Table 9](A09.md) · [Table 15](A12.md) · [Table S22](S06.md) · [Table S23](S08.md) · [Table S24](S09.md).
- **Model identity.** The external comparison uses the retained primary Llama FT predictions; the budget curve uses the earlier budget-study fits. We verified the output paths and documented training settings. The saved outputs identify the historical run. A checksum of the original fine-tuned Llama weights was unavailable. [Comparator provenance](S02.md).
- **Claim limits.** The GTE budget comparison matches parent identities, while optimization effort and architecture differ. The protocol records the planned GTE contrast without independently proving its timing. CoRank's native release verifies the final metric and leaves the coarse-stage input unresolved. [Budget design](S07.md) · [Statistical scope](S09.md) · [Native CoRank](S04.md).
- **Source details.** The supplement identifies the separate reply-review CSV, and the related-work paragraph describes the user interactions and citation histories documented by the KAIS survey. [Sample location](S03.md) · [Survey evidence](R04.md).

## Change index


### Article

| Change | Revised file and inclusive line span |
|---|---|
| [Abstract and principal findings](A01.md) | `article.tex` 53–71 |
| [Contributions and comparison design](A02.md) | `article.tex` 111–115 |
| [Related work and ranking inputs](A03.md) | `article.tex` 175–182 |
| [Matched GTE training protocol](A04.md) | `article.tex` 324–329 |
| [CSFCube weighting and sampling units](A05.md) | `article.tex` 472–474 |
| [Multiple-comparison families](A06.md) | `article.tex` 483–485 |
| [Figure 2 and the supervision-budget findings](A07.md) | `article.tex` 666–674 |
| [Which models supplied the predictions](A08.md) | `article.tex` 855–858 |
| [Table 9 matched LitSearch rows](A09.md) | `article.tex` 872–883 |
| [LitSearch differences versus CoRank and OpenScholar](A10.md) | `article.tex` 909–917 |
| [CSFCube comparisons and their statistical interpretation](A11.md) | `article.tex` 1175–1180 |
| [Table 15 matched CSFCube rows](A12.md) | `article.tex` 1194–1199 |
| [Table 15 caption and external references](A13.md) | `article.tex` 1209–1209 |
| [Discussion of supervision, controls and limits](A14.md) | `article.tex` 1333–1335 |
| [Conclusion and scope of transfer](A15.md) | `article.tex` 1371–1383 |


### Supplement

| Change | Revised file and inclusive line span |
|---|---|
| [Supplement guide and cross-references](S01.md) | `article_supplement.tex` 53–55 |
| [S17 cohorts and historical comparator](S02.md) | `article_supplement.tex` 1557–1569 |
| [S17 matched CoRank setup and reply audit](S03.md) | `article_supplement.tex` 1570–1591 |
| [S17 native CoRank score reproduction](S04.md) | `article_supplement.tex` 1592–1597 |
| [S17 OpenScholar transfer protocol](S05.md) | `article_supplement.tex` 1598–1609 |
| [S17 paired inference and Table S22](S06.md) | `article_supplement.tex` 1610–1641 |
| [S18 parent mapping and nine training runs](S07.md) | `article_supplement.tex` 1642–1658 |
| [S18 Table S23 and Figure S3](S08.md) | `article_supplement.tex` 1659–1696 |
| [S18 paired budget comparisons and Table S24](S09.md) | `article_supplement.tex` 1697–1725 |

[Repository inventory for S17 and S18](S10.md).


### Bibliography

| Change | Revised file and inclusive line span |
|---|---|
| [Tian et al. — CoRank](R01.md) | `references.bib` 241–250 |
| [Asai et al. — OpenScholar](R02.md) | `references.bib` 251–260 |
| [Kang et al. — CCQGen](R03.md) | `references.bib` 261–269 |
| [Zhang et al. — scholarly recommendation](R04.md) | `references.bib` 270–278 |


## How to reproduce the checks

Use the repository root containing `benchmarks/` and `results/`. These examples use a fresh temporary directory and the dependencies listed in the [revision guide](../benchmarks/revision_study/README.md).

```bash
work=$(mktemp -d)
mkdir -p "$work/gte" "$work/os"
tar -xzf results/revision_study/gte-budget-results.tar.gz -C "$work/gte"
tar -xzf results/revision_study/openscholar-results.tar.gz -C "$work/os"
python -B benchmarks/revision_study/analyze_budgets.py "$work/gte" "$work/regte"
python -B benchmarks/revision_study/openscholar.py score "$work/os/inputs" "$work/os/runs" "$work/reos"
python -B benchmarks/revision_study/audit_corank.py --out "$work/reco"
```

Compare `regte/budget_scores.csv`, `regte/budget_audit.json` and `regte/litsearch_budget_curves.png` with the files in `results/revision_study/`; compare `reos/` with the matching files under `$work/os/results/`; compare `reco/` with `results/revision_study/corank-audit/`. The CPU native scoring command, dependency and exact input filenames are in step 7 of the [study guide](../benchmarks/revision_study/README.md). [Native metric result](S04.md).

For this audit we also reconstructed **both CoRank ranking stages for all 647 cases from the saved replies**, computed the previously unlisted CoRank Recall@5 from the matched gold IDs, recomputed all added BM25 and primary Llama LitSearch rows from ID rankings, and checked the three historical aspect-control rows from their 597-query rankings. GTE's analyzer independently reconstructs the nine manifests and checks the 12 historical ranking files. OpenScholar's scorer verifies the candidate order and ranking implied by every saved logit vector. GPU fitting and model generation were documented from manifests, code and retained outputs. Comparisons of text artifacts allow LF/CRLF normalization; all displayed file hashes below use the actual bytes of this checkout.

## Audit inputs

| File or evidence archive | SHA-256 |
|---|---|
| [original_sources.zip](../original_sources.zip) | `fd09a7c293ee7c56a3f631612f3c35afc5e1a15d244d75fa78602fe81f0f4084` |
| [revised_sources.zip](../revised_sources.zip) | `0593bee628871fa606fe5e6c1857d929cdfb92d3758275a8dd34140961b8351d` |
| [article.pdf](../article.pdf) | `4b6c7293e5e124e5f83a080a9f5e247ba5e6ec54ce91b5984c8bf60fa5e92b70` |
| [ESM_1.pdf](../ESM_1.pdf) | `44b972c786b5146130483d5d5586ac66204099a6f56fbc5d4a24ead59ef9b36d` |
| [gte-budget-results.tar.gz](../results/revision_study/gte-budget-results.tar.gz) | `c769d0d2f23053710ba7c2627da6a290a67e4642b05496d23b65c1335fd0f66c` |
| [openscholar-results.tar.gz](../results/revision_study/openscholar-results.tar.gz) | `8895f25fa97bc5ff817ab9377b2e71985b2789ea6df0752d9fa501755ef8b005` |
| [corank-lit-paper.tar.gz](../results/corank/corank-lit-paper.tar.gz) | `bdfc245d2584e1130fcadc8005feefc8d58e42c612482d1284db968758cc586e` |
| [corank-csf-paper.tar.gz](../results/corank/corank-csf-paper.tar.gz) | `65970d134792d95dba490d2662b32ddfa4eb7569cc1a4dc0565a65169a1add03` |
