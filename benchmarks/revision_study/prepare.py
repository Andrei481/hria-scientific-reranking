"""Recover the Llama parent subsets and identify their frozen GTE training lists."""
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "resources"
WORK = Path(sys.argv[1])
EXPECTED = {42: (144, 348), 2026: (147, 406), 3407: (160, 389)}
FULL_HASH = "7c649c816c78778777afcddc011dafd345a6847d2fd6d4e082b58bad75e5bc4f"
catalog = collections.defaultdict(set)
lookup = collections.defaultdict(list)
source = RES / "HRIA/reranking_dataset_doris_mae.jsonl"
for line in source.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if max(row["candidate_scores"]) <= 0:
        continue
    ids = row["candidate_pool"]
    parent = hashlib.sha256("|".join(map(str, sorted(ids))).encode()).hexdigest()
    category = row["original_query_type"]
    catalog[category].add(parent)
    lookup[row["aspect_id"], row["query_text"], category].append(
        (parent, dict(zip(ids, row["candidate_scores"], strict=True)))
    )

assert len(catalog) == 5 and all(len(group) == 20 for group in catalog.values())
frozen = next((RES / "New folder/modernbert_supervised_baseline").rglob("dorismae_listwise_4494.jsonl.gz"))
parents, aspects, sizes = [], [], []
digest = hashlib.sha256()
with gzip.open(frozen, "rb") as stream:
    for line in stream:
        digest.update(line)
        row = json.loads(line)
        matches = {parent for parent, grades in lookup[
            row["aspect_id"], row["query"], row["original_query_type"]
        ] if all(grades.get(doc) == score for doc, score in
                 zip(row["candidate_ids"], row["labels"], strict=True))}
        if len(matches) != 1:
            raise ValueError(f"Ambiguous parent at frozen list {len(parents)}: {matches}")
        parents.append(matches.pop())
        aspects.append(row["source_row_id"])
        sizes.append(len(row["labels"]))
assert digest.hexdigest() == FULL_HASH and len(parents) == 4494
WORK.mkdir(parents=True, exist_ok=True)
for seed, counts in EXPECTED.items():
    for budget, count in zip((10, 25, 100), (*counts, 1498), strict=True):
        selected = set()
        for category, group in catalog.items():
            ordered = sorted(group)
            key = hashlib.sha256(f"{seed}||{category}".encode()).hexdigest()
            random.Random(int(key[:16], 16)).shuffle(ordered)
            selected.update(ordered[:budget // 5])
        indices = [i for i, parent in enumerate(parents) if parent in selected]
        assert len(selected) == budget and len(indices) == count * 3
        assert len({aspects[i] for i in indices}) == count
        record = dict(seed=seed, budget=budget, parents=sorted(selected), aspects=count,
                      lists=len(indices), document_pairs=sum(sizes[i] for i in indices),
                      indices=indices, full_sha256=FULL_HASH)
        path = WORK / f"b{budget}-s{seed}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(path.name, count, len(indices), record["document_pairs"])
