"""Re-score the authors' archived LitSearch run using their pinned evaluator."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

from features import upstream
from prepare import digest, write_json


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, help="Override the bundled CoRank source directory")
    p.add_argument("--qrels", type=Path, required=True, help="custom_litsearch/qrels/test.tsv")
    p.add_argument("--scores", type=Path, required=True, help="Final hirank query->doc->score JSON")
    p.add_argument("--coarse", type=Path, help="Check top-20 membership against released coarse scores")
    p.add_argument("--reported", type=Path, help="Check the two metrics against the authors' final summary")
    p.add_argument("--out", type=Path, help="Write machine-readable results separately from evaluator stdout")
    args = p.parse_args()
    file = upstream(args.upstream) / "src/prerank/evaluator.py"
    spec = importlib.util.spec_from_file_location("corank_native_eval", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    gold = {}
    with args.qrels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            gold.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    results = json.loads(args.scores.read_text(encoding="utf-8"))
    if not results or set(results) != set(gold):
        raise ValueError(f"Native archive coverage mismatch: {len(results)} rankings, {len(gold)} queries")
    ndcg, _, recall, _ = module.evaluate(gold, results, [10])
    summary = dict(queries=len(gold), qrels_sha256=digest(args.qrels), scores_sha256=digest(args.scores),
                   nDCG10_percent=100*ndcg["NDCG@10"], recall10_percent=100*recall["Recall@10"])
    if args.reported:
        reported = json.loads(args.reported.read_bytes())
        summary["matches_released_metrics"] = (ndcg["NDCG@10"] == reported["ndcg"]["NDCG@10"]
                                               and recall["Recall@10"] == reported["recall"]["Recall@10"])
        summary["reported_sha256"] = digest(args.reported)
    if args.coarse:
        coarse = json.loads(args.coarse.read_bytes())
        if coarse.keys() != results.keys() or any(coarse[q].keys() != results[q].keys() for q in results):
            raise ValueError("Released coarse and final candidate pools differ")
        def top20(scores):
            return set(sorted(scores, key=scores.get, reverse=True)[:20])
        summary["coarse_sha256"] = digest(args.coarse)
        summary["queries_with_same_top20_membership"] = sum(top20(coarse[q]) == top20(results[q]) for q in results)
    if args.out:
        write_json(args.out, summary)
    print(json.dumps(summary, indent=2))
