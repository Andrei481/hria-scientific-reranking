"""Re-score the authors' archived LitSearch run using their pinned evaluator."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

from features import upstream
from prepare import digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, help="Override the bundled CoRank source directory")
    p.add_argument("--qrels", type=Path, required=True, help="custom_litsearch/qrels/test.tsv")
    p.add_argument("--scores", type=Path, required=True, help="Final hirank query->doc->score JSON")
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
    print(json.dumps(dict(queries=len(gold), qrels_sha256=digest(args.qrels),
                          scores_sha256=digest(args.scores), nDCG10_percent=100*ndcg["NDCG@10"],
                          recall10_percent=100*recall["Recall@10"]), indent=2))
