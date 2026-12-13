"""Verify and summarize the unpacked GTE budget archive against retained rankings."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corank"))
from prepare import CSF, LIT, ROOT, cases_for, digest, read_lines, write_json
from score import csf_metrics, holm_adjust, ndcg_at_k, paired_inference, ranking_eval, recall_at_k

SEEDS = (42, 2026, 3407)
BUDGETS = (10, 25, 100)
RETRIEVERS = ("bm25", "grit", "qwen3")
LIT_METRICS = ("R@20", "R@5", "nDCG@20")
CSF_METRICS = ("R@20", "nDCG%@20")
REVIEW = ROOT / "resources/New folder/results_review"
HIST = ROOT / "resources/New folder/ranking_pretrained_compact_baseline/ranking_pretrained_compact_baseline"


def load(path):
    return json.loads(path.read_bytes())


def lit_scores(path, reference):
    rows = {r["query"]: r for r in read_lines(path)}
    assert set(rows) == set(reference) and sum(1 for _ in read_lines(path)) == 597, path
    result = []
    for query in sorted(reference):
        case, row = reference[query], rows[query]
        pool = case["candidates"]
        rank = list(map(str, row["retrieved"][:100]))
        gold = list(case["gold"])
        assert list(map(str, row["pre_reranked"][:100])) == pool, (path, query)
        assert len(rank) == len(set(rank)) == 100 and set(rank) == set(pool), path
        assert set(map(str, row["corpusids"])) == set(gold), path
        result.append([recall_at_k(rank, gold, 20), recall_at_k(rank, gold, 5), ndcg_at_k(rank, gold, 20)])
    return np.array(result)


def csf_scores(directory, variant, cases, fold_masks):
    method = variant["experiment"]
    prefix = f"test-pid2pool-csfcube-{method}-"
    facets = {f: load(directory / f"{prefix}{f}-ranked.json") for f in ("background", "method", "result")}
    with (directory / f"{prefix}all-perq.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    per_query = {r["paper_id"]: r for r in rows}
    assert len(per_query) == len(rows) == sum(map(len, facets.values())) == 50
    result = []
    for c in cases:
        ranked = [doc for doc, score in facets[c["facet"]][c["paper_id"]]]
        assert len(ranked) == len(c["candidates"]) and set(ranked) == set(c["candidates"])
        metrics = csf_metrics(ranked, c["gold"])
        values = [metrics[m] for m in CSF_METRICS]
        row = per_query[c["qid"]]
        np.testing.assert_allclose(values, [float(row["recall"]), float(row["ndcg%20"])], atol=1e-12)
        result.append(values)
    values = np.array(result)
    text = "metrics-zero-shot-all.txt" if "zeroshot" in method else "metrics-all.txt"
    reported = [float(x) for x in (directory / text).read_text().strip().splitlines()[-1].split(",")]
    np.testing.assert_allclose(fold_mean(values, fold_masks), [reported[2], reported[5]], atol=0.000051)
    return values


def fold_mean(values, masks):
    return np.mean([values[mask].mean(axis=0) for mask in masks], axis=0)


def inference(candidate, reference, keys):
    tests = []
    for i in (0, 2):
        r = paired_inference(candidate=candidate[:, i], reference=reference[:, i], cluster_ids=keys,
                             bootstrap_replicates=10000, permutation_replicates=10000,
                             bootstrap_seed=42, permutation_seed=2026)
        tests.append(dict(metric=LIT_METRICS[i], **r))
    for t, p in zip(tests, holm_adjust([t["p_raw"] for t in tests])):
        t["p_holm"] = p
    return tests


def csf_inference(differences, cases, masks):
    papers, groups = np.unique([c["paper_id"] for c in cases], return_inverse=True)
    n = len(papers)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=10000)
    signs = np.random.default_rng(2026).choice([-1, 1], size=(10000, n))
    bootstrap = np.zeros((len(weights), len(CSF_METRICS)))
    contribution = np.zeros((n, len(CSF_METRICS)))
    for mask in masks:
        counts = np.bincount(groups[mask], minlength=n)
        sums = np.zeros_like(contribution)
        np.add.at(sums, groups[mask], differences[mask])
        denominators = weights @ counts
        assert np.all(denominators > 0)
        bootstrap += (weights @ sums) / denominators[:, None] / len(masks)
        contribution += sums / mask.sum() / len(masks)
    delta = fold_mean(differences, masks)
    limits = np.quantile(bootstrap, [.025, .975], axis=0)
    extreme = (np.abs(signs @ contribution) >= np.abs(delta) - 1e-14).sum(axis=0)
    raw = (1 + extreme) / (1 + len(signs))
    return [dict(metric=m, delta=delta[i], ci95_low=limits[0,i], ci95_high=limits[1,i],
                 p_raw=raw[i], p_holm=p, clusters=n, cases=len(cases))
            for i, (m, p) in enumerate(zip(CSF_METRICS, holm_adjust(raw)))]


def summarize(unpacked, out):
    reference = {r: {c["query"]: c for c in cases_for("litsearch", r)} for r in RETRIEVERS}
    keys = sorted(reference["bm25"])
    assert all(sorted(group) == keys for group in reference.values())
    cases = cases_for("csfcube")
    folds = ranking_eval.facet2folds["all"]
    masks = [np.array([c["qid"] in folds[f] for c in cases]) for f in ("fold1_test", "fold2_test")]
    assert [m.sum() for m in masks] == [26, 24] and np.all(masks[0] != masks[1])
    lit, csf, fits = {}, {}, []
    historical_matches = {}
    with tempfile.TemporaryDirectory() as split_dir:
        subprocess.run([sys.executable, str(Path(__file__).with_name("prepare.py")), split_dir],
                       check=True, stdout=subprocess.DEVNULL)
        for b in BUDGETS:
            for seed in SEEDS:
                name = f"b{b}-s{seed}.json"
                assert load(Path(split_dir) / name) == load(unpacked / "splits" / name), name
    for b in BUDGETS:
        for seed in SEEDS:
            tag = f"b{b}-s{seed}"
            directory = unpacked / "runs" / tag
            split_file = unpacked / "splits" / f"{tag}.json"
            split = load(split_file)
            train = load(next(directory.glob("models/*/training_manifest.json")))
            assert train["subset_manifest_sha256"] == digest(split_file)
            assert train["training_supervision_sha256"] == split["full_sha256"]
            assert train["parent_budget"] == split["budget"] == len(set(split["parents"])) == b
            assert train["seed"] == split["seed"] == seed and train["training_examples"] == split["lists"]
            assert train["resolved_model_revision"] == "204bdd4d405882a9e8ca9452c223fc49f02e8451"
            assert train["train_metrics"]["epoch"] == train["epochs"] == 2
            fits.append(dict(budget=b, seed=seed, aspects=split["aspects"], lists=split["lists"],
                             pairs=split["document_pairs"], steps=train["optimizer_steps"],
                             seconds=train["training_seconds"]))
            lm = load(directory / "litsearch/litsearch_evaluation_manifest.json")
            cm = load(directory / "csfcube/csfcube_evaluation_manifest.json")
            for variant in ("zero_shot", "dorismae_adapted"):
                budget = 0 if variant == "zero_shot" else b
                arrays = []
                for retriever in RETRIEVERS:
                    rec = lm["runs"][variant][retriever]
                    path = directory / "litsearch" / Path(rec["output"]).name
                    assert digest(path) == rec["output_sha256"]
                    values = lit_scores(path, reference[retriever])
                    reported = load(path.with_suffix(".metrics.json"))["overall_avg"]
                    np.testing.assert_allclose(values.mean(axis=0), [reported[k] for k in ("R@20","R@5","NDCG@20")])
                    arrays.append(values)
                for facet, rec in cm["runs"][variant].items():
                    path = directory / "csfcube" / Path(rec["output"]).name
                    assert digest(path) == rec["output_sha256"]
                case_values = csf_scores(directory / "csfcube", cm["model_variants"][variant], cases, masks)
                lit_key = ("GTE", budget, seed if budget else 0)
                csf_key = lit_key[1:]
                if lit_key in lit:
                    np.testing.assert_array_equal(lit[lit_key], arrays)
                    np.testing.assert_array_equal(csf[csf_key], case_values)
                lit[lit_key], csf[csf_key] = np.array(arrays), case_values
                if b == 100 and seed == 3407:
                    for ds, records in (("litsearch", lm["runs"][variant]), ("csfcube", cm["runs"][variant])):
                        for k, rec in records.items():
                            name = Path(rec["output"]).name
                            old = (HIST / ds / name).read_bytes().replace(b"\r\n", b"\n")
                            new = (directory / ds / name).read_bytes().replace(b"\r\n", b"\n")
                            historical_matches[f"{ds}/{variant}/{k}"] = old == new
    for b in (0, 10, 25, 50, 75, 100):
        for seed in (SEEDS if b else [0]):
            arrays = []
            for r in RETRIEVERS:
                name = f"LitSearch.title_abstract.{r}.reranked.jsonl"
                if b:
                    path, = REVIEW.glob(f"*parent_budget_{b}_seed_{seed}/*/k_100/{name}")
                else:
                    path = LIT / "results/reranking/llama3/base/k_100" / name
                arrays.append(lit_scores(path, reference[r]))
            lit["Llama", b, seed] = np.array(arrays)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    def report_rows(dataset, model, budget, cohort, values, names):
        for i, name in enumerate(names):
            scores = values[:, i] * 100
            records.append(dict(dataset=dataset, model=model, parents=budget, cohort=cohort, metric=name,
                                mean_percent=float(scores.mean()), seed_sd_pp=float(scores.std(ddof=1)) if budget else None))
    def runs(model, budget):
        return np.array([lit[model,budget,s] for s in (SEEDS if budget else [0])])
    for model, b in sorted({k[:2] for k in lit}):
        group = runs(model, b)
        for j, r in enumerate(RETRIEVERS):
            report_rows("LitSearch", model, b, r, group[:,j].mean(axis=1), LIT_METRICS)
        report_rows("LitSearch", model, b, "retriever mean", group.mean(axis=(1,2)), LIT_METRICS)
    for b in (0, *BUDGETS):
        group = [fold_mean(csf[b,s], masks) for s in (SEEDS if b else [0])]
        report_rows("CSFCube","GTE",b,"equal-fold test",np.array(group),CSF_METRICS)
    with (out / "budget_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tests = {model: inference(runs(model,100).mean(axis=(0,1)),runs(model,25).mean(axis=(0,1)),keys)
             for model in ("GTE","Llama")}
    csf_delta = np.mean([csf[100,s] - csf[25,s] for s in SEEDS], axis=0)
    write_json(out / "budget_audit.json", dict(training=fits, reconstructed_splits_matched=len(fits),
               historical_ranking_files_equal=historical_matches, litsearch_100_minus_25=tests,
               csfcube_gte_100_minus_25=csf_inference(csf_delta, cases, masks)))
    return records


def plot(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    for j, metric in enumerate(("R@20","nDCG@20")):
        for model, color, marker in (("GTE","#00776e","o"),("Llama","#8a461a","s")):
            rows = sorted((r for r in records if r["cohort"]=="retriever mean" and r["model"]==model and r["metric"]==metric),
                          key=lambda r:r["parents"])
            x = [r["parents"] for r in rows]
            y = np.array([r["mean_percent"] for r in rows])
            sd = [r["seed_sd_pp"] or 0 for r in rows]
            for i, scores in enumerate((y, y-y[0])):
                axes[i,j].errorbar(x,scores,yerr=sd,color=color,marker=marker,label=model,capsize=3)
                axes[i,j].grid(axis="y",alpha=.22)
        axes[0,j].set_title(metric)
        axes[1,j].set_xlabel("DORIS-MAE parent queries")
        axes[1,j].set_xticks([0,10,25,50,75,100])
    axes[0,0].set_ylabel("Absolute score (%)")
    axes[1,0].set_ylabel("Change from released model (pp)")
    axes[0,0].legend()
    fig.suptitle("LitSearch transfer across supervision budgets\n597 queries · mean across three retrievers · bars show one seed SD")
    fig.savefig(output / "litsearch_budget_curves.png",dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unpacked", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(summarize(args.unpacked,args.out),args.out)
