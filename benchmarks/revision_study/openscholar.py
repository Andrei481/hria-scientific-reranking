"""Evaluate the released OpenScholar reranker on the manuscript's frozen pools."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corank"))
from prepare import cases_for, load_prepared, write_json
from score import baseline_scores, csf_metrics, holm_adjust, lit_metrics, paired_inference
from score import ranking_eval, recall_at_k

MODEL = "OpenSciLM/OpenScholar_Reranker"
REVISION = "f371d9d9a5c47d5b89dfa130d8d6fa303f27126e"
COHORTS = ("bm25", "grit", "qwen3", "csfcube")
MAX_LENGTH = 512


def inputs(root, cohort):
    manifest, cases, corpus = load_prepared(root / cohort)
    dataset = "csfcube" if cohort == "csfcube" else "litsearch"
    if manifest["dataset"] != dataset or cases != cases_for(dataset, cohort):
        raise ValueError(f"{cohort}: prepared inputs differ from the retained cohort")
    return manifest, cases, corpus


def rank(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest, cases, corpus = inputs(args.inputs, args.cohort)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION)
    model.to(device="cuda", dtype=torch.float32).eval()
    run = dict(model=MODEL, revision=REVISION, inputs=manifest, max_length=MAX_LENGTH,
               precision="float32", truncation="longest_first", batch_size=args.batch_size,
               gpu=torch.cuda.get_device_name(), rows=[])
    with torch.inference_mode():
        for case in cases[:args.limit]:
            candidates = case["candidates"]
            scores = []
            for start in range(0, len(candidates), args.batch_size):
                docs = [corpus[i] for i in candidates[start:start + args.batch_size]]
                tokens = tokenizer([case["query"]] * len(docs), docs, padding=True,
                                   truncation="longest_first", max_length=MAX_LENGTH,
                                   return_tensors="pt").to("cuda")
                logits = model(**tokens).logits
                if logits.shape != (len(docs), 1) or not torch.isfinite(logits).all():
                    raise ValueError(f"Invalid relevance logits at {case['qid']}")
                scores.extend(logits[:, 0].cpu().tolist())
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            run["rows"].append(dict(qid=case["qid"], candidates=candidates, scores=scores,
                                    ranked=[candidates[i] for i in order]))
    write_json(args.output, run)
    print(f"{args.output}: {len(run['rows'])} cases")


def paired_results(differences, keys, clusters, metrics):
    results = {}
    for metric in metrics:
        results[metric] = paired_inference(
            reference=[0.0] * len(keys), candidate=[differences[k][metric] for k in keys],
            cluster_ids=clusters, bootstrap_replicates=10000, permutation_replicates=10000,
            bootstrap_seed=42, permutation_seed=2026)
    adjusted = holm_adjust([result["p_raw"] for result in results.values()])
    for result, p in zip(results.values(), adjusted):
        result["p_holm"] = p
        # Only the paired differences were supplied to the statistical routine.
        del result["reference_mean"], result["candidate_mean"]
    return results


def score(args):
    summary, lit_differences = {}, {}
    for cohort in COHORTS:
        manifest, cases, _ = inputs(args.inputs, cohort)
        run = json.loads((args.runs / f"{cohort}.json").read_bytes())
        if (run["inputs"] != manifest or run["model"] != MODEL or run["revision"] != REVISION
                or run["max_length"] != MAX_LENGTH or run["precision"] != "float32"
                or run["truncation"] != "longest_first"):
            raise ValueError(f"{cohort}: incompatible run")
        dataset = manifest["dataset"]
        historical = baseline_scores(dataset, cases, cohort)["FT"]
        metrics = ("R@20", "nDCG%@20" if dataset == "csfcube" else "nDCG@20")
        rows, differences, facets = {}, {}, {}
        for case, row in zip(cases, run["rows"], strict=True):
            key, pool = case["qid"], case["candidates"]
            scores = row["scores"]
            if (row["qid"] != key or row["candidates"] != pool or len(scores) != len(pool)
                    or not all(map(math.isfinite, scores))):
                raise ValueError(f"{cohort}/{key}: invalid scores or input pool")
            score_by_id = dict(zip(pool, scores, strict=True))
            ranked = sorted(pool, key=score_by_id.__getitem__, reverse=True)
            if row["ranked"] != ranked:
                raise ValueError(f"{cohort}/{key}: ranking differs from saved logits")
            if dataset == "litsearch":
                values = lit_metrics(ranked, case["gold"])
                values["R@5"] = recall_at_k(ranked, list(case["gold"]), 5)
                unit = case["query"]
            else:
                values = csf_metrics(ranked, case["gold"])
                facets.setdefault(case["facet"], {})[case["paper_id"]] = [
                    [doc, -i] for i, doc in enumerate(ranked)]
                unit = key
            rows[key] = values
            differences[unit] = {m: historical[key][m] - values[m] for m in metrics}
        write_json(args.out / f"{cohort}-per-query.json", rows)
        if dataset == "litsearch":
            lit_differences[cohort] = differences
            summary[cohort] = {m: mean(r[m] for r in rows.values())
                               for m in ("R@5", "R@10", "R@20", "nDCG@10", "nDCG@20")}
        else:
            for facet, records in facets.items():
                write_json(args.out / f"test-pid2pool-csfcube-openscholar-{facet}-ranked.json", records)
            folds = ranking_eval.facet2folds["all"]
            summary[cohort] = {m: mean(mean(rows[q][m] for q in folds[f])
                                       for f in ("fold1_test", "fold2_test")) for m in metrics}
            summary["csfcube_pooled_FT_minus_OpenScholar"] = paired_results(
                differences, [c["qid"] for c in cases], [c["paper_id"] for c in cases], metrics)

    keys = sorted(lit_differences["qwen3"])
    if any(set(group) != set(keys) for group in lit_differences.values()):
        raise ValueError("LitSearch retrievers disagree on query identity")
    metrics = ("R@20", "nDCG@20")
    averages = {q: {m: mean(group[q][m] for group in lit_differences.values())
                    for m in metrics} for q in keys}
    summary["litsearch_retriever_mean_FT_minus_OpenScholar"] = paired_results(
        averages, keys, keys, metrics)
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    ranking = stages.add_parser("rank")
    ranking.add_argument("inputs", type=Path)
    ranking.add_argument("cohort", choices=COHORTS)
    ranking.add_argument("output", type=Path)
    ranking.add_argument("--batch-size", type=int, default=16)
    ranking.add_argument("--limit", type=int, help="first N cases for a pilot")
    scoring = stages.add_parser("score")
    for name in ("inputs", "runs", "out"):
        scoring.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.stage == "score":
        score(args)
    elif args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--batch-size and --limit must be positive")
    else:
        rank(args)
