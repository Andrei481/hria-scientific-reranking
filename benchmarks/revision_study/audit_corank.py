"""Reproduce the CPU fallback audit from the two retained CoRank archives."""
import argparse
import csv
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

CORANK = Path(__file__).resolve().parents[1] / "corank"
sys.path.insert(0, str(CORANK))
from prepare import ROOT, atomic_text, cases_for, digest, write_json
from score import csf_metrics, ranking_eval


def load(path):
    return json.loads(path.read_bytes())


def review(record):
    reply = record["response"].strip()
    ids = [int(i) for i in re.findall(r"\[(\d+)\]", reply)]
    pool_size = len(record["order"])
    labels = []
    try:
        # Literal delimiter and bracket stripping from the archived Llama parser.
        parsed = [int(p.strip("[]")) for p in reply.split(" > ") if p.strip("[]")]
        accepted = len({i for i in parsed if 0 <= i < pool_size})
        labels.append("valid short list" if 0 < accepted < 20 else f"{accepted} IDs accepted")
    except ValueError:
        accepted = 0
        if reply.endswith(">"):
            labels.append("trailing delimiter")
        if "\n" in reply:
            labels.append("newline interrupts delimiter or bracket parsing")
        if not labels:
            labels.append("malformed ranking token")
    assert accepted == record["parsed"], reply
    if len(set(ids)) < len(ids):
        labels.append("duplicate IDs present")
    if any(i >= pool_size for i in ids):
        labels.append("out-of-range IDs present")
    return "; ".join(labels)


def audit(tag, dataset, work, writer):
    archives = ROOT / "results/corank"
    archive = archives / f"corank-{tag}-paper.tar.gz"
    expected = Path(str(archive) + ".sha256").read_text().split()[0]
    if digest(archive) != expected:
        raise ValueError(f"Checksum mismatch: {archive}")
    with tarfile.open(archive) as bundle:
        bundle.extractall(work, filter="data")
    runs = work / f"{tag}-runs"
    subprocess.run([sys.executable, "-B", str(CORANK / "score.py"), "--dataset", dataset,
                    "--prepared", str(work / tag), "--runs", str(runs), "--out", str(work / "rescored")],
                   check=True, stdout=subprocess.DEVNULL)
    for name in ("summary.json", "per_query.json"):
        if load(work / "rescored" / name) != load(work / f"{tag}-scores" / name):
            raise ValueError(f"Rescored {tag}/{name} differs from archive")
    groups = defaultdict(list)
    for path in sorted((runs / "coarse").glob("*.json")):
        record = load(path)
        n = record["parsed"]
        group = "zero" if n == 0 else "1-19" if n < 20 else "20+"
        groups[group, record["finish_reason"]].append((path.stem, record))
    totals = load(work / f"{tag}-paper-metadata" / "diagnostics.json")
    assert sum(map(len, groups.values())) == totals["cases"]
    assert sum(len(v) for (g, _), v in groups.items() if g != "20+") == totals["coarse_under_20"]
    assert sum(len(v) for (_, f), v in groups.items() if f == "length") == totals["coarse_length"]
    rng = random.Random(42)
    reviewed = 0
    for (group, finish), items in sorted(groups.items()):
        for qid, record in rng.sample(items, min(10, len(items))):
            writer.writerow([tag, qid, record["parsed"], finish, group, record["response"], review(record)])
            reviewed += 1
    rows = load(work / "rescored/summary.json")["means"]
    if dataset == "csfcube":
        initial = {c["qid"]: csf_metrics(c["candidates"], c["gold"]) for c in cases_for(dataset)}
        folds = ranking_eval.facet2folds["all"]
        starting = {m: mean(mean(initial[q][m] for q in folds[f]) for f in ("fold1_test", "fold2_test"))
                    for m in ("R@20", "nDCG%@20")}
    else:
        starting = rows["retrieval"]
    assert rows["coarse"]["R@20"] == rows["CoRank"]["R@20"]
    print(f"{dataset}: scores reproduced, {totals['coarse_under_20']}/{totals['cases']} "
          f"below 20, {totals['coarse_length']} length stops, {reviewed} sampled replies")
    return dict(starting_order=starting, coarse=rows["coarse"], final=rows["CoRank"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/revision_study/corank-audit")
    out = parser.parse_args().out
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["dataset", "qid", "parsed", "finish", "stratum", "response", "review"])
    with tempfile.TemporaryDirectory() as tmp:
        stages = {tag: audit(tag, ds, Path(tmp) / tag, writer)
                  for tag, ds in (("lit", "litsearch"), ("csf", "csfcube"))}
    atomic_text(out / "reply-review.csv", buffer.getvalue())
    write_json(out / "stage-comparison.json", stages)
    print(out.resolve())
