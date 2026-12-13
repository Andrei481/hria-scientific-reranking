"""Prepare the frozen evaluation cases and candidate texts for a matched CoRank run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
LIT = ROOT / "resources/LitSearch"
CSF = ROOT / "resources/CSFCube"
PIN = "3217d8d8c99764360254e050dabea8c95e6447ae"
LIT_REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"


def read_lines(path):
    with path.open(encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n",
                            delete=False) as handle:
        handle.write(content)
    os.replace(handle.name, path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def retrieval_path(retriever):
    return LIT / "results/retrieval" / f"LitSearch.title_abstract.{retriever}.jsonl"


def csf_records():
    return {r["paper_id"]: r for r in read_lines(CSF / "abstracts-csfcube-preds.jsonl")}


def formatted(row):
    return f"Title: {row['title']}\nAbstract: {row['abstract']}"


def cases_for(dataset, retriever="qwen3"):
    cases = []
    if dataset == "litsearch":
        for i, row in enumerate(read_lines(retrieval_path(retriever))):
            pool = list(map(str, row["retrieved"][:100]))
            if len(pool) != 100:
                raise ValueError(f"Short retrieval list on row {i}")
            cases.append(dict(qid=f"lit-{i:04d}", query=row["query"], candidates=pool,
                              gold={str(k): 1 for k in row["corpusids"]}))
        if len(cases) != 597 or len({c["query"] for c in cases}) != 597:
            raise ValueError("Expected 597 distinct LitSearch queries")
    else:
        papers = csf_records()
        for facet in ("background", "method", "result"):
            pools = json.loads((CSF / f"test-pid2anns-csfcube-{facet}.json").read_text())
            for pid, row in pools.items():
                pool = row["cands"]
                cases.append(dict(qid=f"{pid}_{facet}", facet=facet, paper_id=pid,
                                  query=formatted(papers[pid]), candidates=pool,
                                  gold=dict(zip(pool, row["relevance_adju"], strict=True))))
        if len(cases) != 50 or len({c["paper_id"] for c in cases}) != 34:
            raise ValueError("Expected 50 cases from 34 CSFCube papers")
    for c in cases:
        if len(c["candidates"]) != len(set(c["candidates"])) or not c["gold"]:
            raise ValueError(f"Invalid candidate list or judgments: {c['qid']}")
    return cases


def collect_texts(rows, wanted, dataset):
    texts = {}
    for row in rows:
        key = str(row["corpusid"] if dataset == "litsearch" else row["paper_id"])
        if key in wanted:
            if key in texts:
                raise ValueError(f"Duplicate corpus identifier {key}")
            words = formatted(row).split()
            texts[key] = " ".join(words[:300] if dataset == "litsearch" else words)
    missing = wanted - texts.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} candidate texts, e.g. {sorted(missing)[:5]}")
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["litsearch", "csfcube"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Validate existing prepared files and reference cases")
    parser.add_argument("--retriever", choices=["qwen3", "grit", "bm25"], default="qwen3")
    parser.add_argument("--corpus-jsonl", type=Path, help="Local LitSearch corpus_clean rows")
    parser.add_argument("--revision", default=LIT_REVISION, help="Hugging Face dataset revision")
    args = parser.parse_args()
    if args.verify:
        manifest, saved, corpus = load_prepared(args.out)
        if manifest["dataset"] != args.dataset or saved != cases_for(args.dataset, args.retriever):
            raise ValueError("Prepared cases disagree with the selected reference cohort")
        if set(corpus) != {d for c in saved for d in c["candidates"]}:
            raise ValueError("Corpus coverage does not match the candidate lists")
        print(json.dumps(manifest, indent=2))
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use an empty preparation directory: {args.out}")
    cases = cases_for(args.dataset, args.retriever)
    wanted = {d for c in cases for d in c["candidates"]}
    if args.dataset == "csfcube":
        rows = csf_records().values()
        source = digest(CSF / "abstracts-csfcube-preds.jsonl")
    elif args.corpus_jsonl:
        rows = read_lines(args.corpus_jsonl)
        source = digest(args.corpus_jsonl)
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        name = "princeton-nlp/LitSearch"
        source = HfApi().dataset_info(name, revision=args.revision).sha
        rows = load_dataset(name, "corpus_clean", split="full", revision=source,
                            streaming=True, columns=["corpusid", "title", "abstract"])
    texts = collect_texts(rows, wanted, args.dataset)
    out = args.out
    for filename, records in [("cases.jsonl", cases), ("corpus.jsonl",
                              ({"_id": k, "text": texts[k]} for k in sorted(texts)))]:
        atomic_text(out / filename, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    manifest = dict(dataset=args.dataset, retriever=args.retriever if args.dataset == "litsearch"
                    else "official facet pools", source=source, cases=len(cases), papers=len(texts),
                    cases_sha256=digest(out / "cases.jsonl"), corpus_sha256=digest(out / "corpus.jsonl"))
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def load_prepared(path):
    manifest = json.loads((path / "manifest.json").read_text())
    for name in ("cases", "corpus"):
        if digest(path / f"{name}.jsonl") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Prepared {name} has changed at {path}")
    return manifest, list(read_lines(path / "cases.jsonl")), {
        r["_id"]: r["text"] for r in read_lines(path / "corpus.jsonl")}


if __name__ == "__main__":
    main()
