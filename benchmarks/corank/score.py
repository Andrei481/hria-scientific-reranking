"""Reproduce the existing comparison rows and score a completed matched run."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from prepare import CSF, LIT, ROOT, cases_for, load_prepared, read_lines, write_json

sys.path.insert(0, str(ROOT / "resources"))
sys.path.insert(0, str(LIT))
sys.path.insert(0, str(CSF / "eval_scripts"))
from evaluate_results import ndcg_at_k, recall_at_k
from tools.paired_statistical_uncertainty import holm_adjust, paired_inference
import ranking_eval


def lit_metrics(rank, gold):
    return {f"{name}@{k}": fn(rank, list(gold), k)
            for name, fn in [("nDCG", ndcg_at_k), ("R", recall_at_k)] for k in (10, 20)}


def csf_metrics(rank, gold):
    values = ranking_eval.compute_metrics([gold[d] for d in rank], 20, 2)
    return {"R@20": values["recall"], "nDCG%@20": values["ndcg%20"]}


def check_stages(pool, coarse, final):
    for ranking in (coarse, final):
        if len(ranking) != len(pool) or set(ranking) != set(pool):
            raise ValueError("Output must be a complete permutation of the exact candidate pool")
    if coarse[20:] != final[20:]:
        raise ValueError("Fine ranking changed membership of the top 20 or the order of its tail")


def baseline_scores(dataset, cases, retriever):
    table = {}
    if dataset == "litsearch":
        for label in ["base", "FT"]:
            filename = f"LitSearch.title_abstract.{retriever}.reranked.jsonl"
            rows = {r["query"]: r for r in read_lines(LIT / "results/reranking/llama3" /
                                                      label / "k_100" / filename)}
            table[label] = {}
            for c in cases:
                row = rows[c["query"]]
                rank = list(map(str, row["retrieved"][:100]))
                if list(map(str,row["pre_reranked"][:100])) != c["candidates"] or (
                        set(map(str,row["corpusids"])) != set(c["gold"])):
                    raise ValueError(f"{label} baseline input mismatch at {c['qid']}")
                check_stages(c["candidates"], rank, rank)
                table[label][c["qid"]] = lit_metrics(rank, c["gold"])
        table["retrieval"] = {c["qid"]: lit_metrics(c["candidates"], c["gold"]) for c in cases}
    else:
        for label, root, method in [
                ("base", CSF / "eval_scripts", "llama3.1_8b_base_vllm_full_list"),
                ("FT", ROOT / "resources/New folder/results_review", "llama3.1_8b_finetune_vllm_full_list")]:
            path = root / ("runs_" + method) / f"test-pid2pool-csfcube-{method}-all-perq.csv"
            with path.open(encoding="utf-8-sig", newline="") as f:
                by_id = {r["paper_id"]: r for r in csv.DictReader(f)}
            table[label] = {c["qid"]: {"R@20": float(by_id[c["qid"]]["recall"]),
                                       "nDCG%@20": float(by_id[c["qid"]]["ndcg%20"])} for c in cases}
    return table


def score(args):
    cases = cases_for(args.dataset, args.retriever)
    diagnostics = []
    if args.runs:
        if not args.prepared:
            raise ValueError("Scoring CoRank requires --prepared for cohort verification")
        manifest, prepared_cases, _ = load_prepared(args.prepared)
        config = json.loads((args.runs / "run.json").read_text())
        if config["cases"] != manifest["cases_sha256"] or config["corpus"] != manifest["corpus_sha256"] or prepared_cases != cases:
            raise ValueError("Run and retained reference cases differ")
    cases = cases[:args.limit]
    metrics = lit_metrics if args.dataset == "litsearch" else csf_metrics
    table = baseline_scores(args.dataset, cases, args.retriever)
    if args.runs:
        table["CoRank"], table["coarse"] = {}, {}
        exports = {}
        for c in cases:
            key = c["qid"]
            r = json.loads((args.runs / f"{key}.json").read_text(encoding="utf-8"))
            if r["qid"] != key or r["candidates"] != c["candidates"]:
                raise ValueError(f"Candidate order or case mismatch at {key}")
            check_stages(c["candidates"], r["coarse"], r["final"])
            coarse_call = json.loads((args.runs / "coarse" / f"{key}.json").read_text(encoding="utf-8"))
            if coarse_call["order"] != r["coarse"]:
                raise ValueError(f"Coarse checkpoint differs from final record at {key}")
            diagnostics.append((len(r["candidates"]), coarse_call, r["fine"]))
            for method, stage in [("CoRank", "final"), ("coarse", "coarse")]:
                table[method][key] = metrics(r[stage], c["gold"])
            if args.dataset == "csfcube":
                exports.setdefault(c["facet"], {})[c["paper_id"]] = [
                    [d, -i] for i,d in enumerate(r["final"])]
        if args.out:
            for facet, records in exports.items():
                write_json(args.out / f"test-pid2pool-csfcube-corank-{facet}-ranked.json", records)
    summary = {"dataset": args.dataset, "cases": len(cases), "scale": "fraction", "means": {}}
    if diagnostics:
        summary["inference"] = {
            "mean_seconds_per_query": mean(a["seconds"]+b["seconds"] for _,a,b in diagnostics),
            "coarse_complete": sum(a["parsed"] == n for n,a,b in diagnostics),
            "fine_complete": sum(b["parsed"] == min(20,n) for n,a,b in diagnostics),
            "coarse_zero_parsed": sum(a["parsed"] == 0 for _,a,b in diagnostics),
            "fine_zero_parsed": sum(b["parsed"] == 0 for _,a,b in diagnostics),
        }
        for field in ("prompt_tokens", "completion_tokens"):
            usages = [c.get("usage") or {} for _,a,b in diagnostics for c in (a,b)]
            if all(field in usage for usage in usages):
                summary["inference"][field] = sum(u[field] for u in usages)
    for name, rows in table.items():
        metrics_list = next(iter(rows.values())).keys()
        if args.dataset == "csfcube" and args.limit is None:
            folds = ranking_eval.facet2folds["all"]
            summary["means"][name] = {m: mean(mean(rows[q][m] for q in folds[f]) for f in
                                                ("fold1_test", "fold2_test")) for m in metrics_list}
        else:
            summary["means"][name] = {m: mean(r[m] for r in rows.values()) for m in metrics_list}
    if args.runs and args.limit is None:
        tests = {}
        for m in ("R@20", "nDCG@20" if args.dataset == "litsearch" else "nDCG%@20"):
            tests[m] = paired_inference(
                reference=[table["CoRank"][c["qid"]][m] for c in cases],
                candidate=[table["FT"][c["qid"]][m] for c in cases],
                cluster_ids=[c.get("paper_id", c["qid"]) for c in cases],
                bootstrap_replicates=10000, permutation_replicates=10000,
                bootstrap_seed=42, permutation_seed=2026)
        for result, p in zip(tests.values(), holm_adjust([r["p_raw"] for r in tests.values()])):
            result["p_holm_two_primary_endpoints"] = p
        summary["FT_minus_CoRank_pooled"] = tests
    if args.out:
        write_json(args.out / "summary.json", summary)
        write_json(args.out / "per_query.json", table)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["litsearch", "csfcube"], required=True)
    p.add_argument("--retriever", choices=["qwen3", "grit", "bm25"], default="qwen3")
    p.add_argument("--prepared", type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int, help="Score only the first N cases for a pilot")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    score(args)
