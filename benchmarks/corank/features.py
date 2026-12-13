"""Build a resumable cache of CoRank document analyses and Contriever vectors."""
import argparse
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from prepare import PIN, ROOT, digest, load_prepared, read_lines


BUNDLED = Path(__file__).resolve().parent / "vendor" / "corank"


def upstream(path=None):
    if path is None:
        path = os.environ.get("CORANK_SRC")
    if path is None:
        work = Path(os.environ.get("CORANK_WORK", BUNDLED.parents[1] / "work"))
        path = next((p for p in (work / "upstream", ROOT / "CoRank")
                     if (p / "src/reranker/vanilla_llama8_reranker.py").is_file()), BUNDLED)
    root = Path(path).resolve()
    if not (root / "src/reranker/vanilla_llama8_reranker.py").is_file():
        raise ValueError(f"Missing official Llama-8B ranker in {root}. Select a populated "
                         "checkout at the pinned revision or the bundled vendor/corank directory.")
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}",
                                        "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if head != PIN:
            raise ValueError(f"Expected CoRank commit {PIN}, found {head} in {root}")
    manifest = json.loads((BUNDLED / "SOURCE.json").read_text(encoding="utf-8"))
    if manifest["commit"] != PIN:
        raise ValueError(f"Expected CoRank commit {PIN}, found {manifest['commit']}")
    for name, expected in manifest["sha256_lf"].items():
        file = root / name
        content = file.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"CoRank source differs from {PIN}: {file}")
    return root


def open_cache(path, manifest, create=False):
    if not create and not path.is_file():
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, analysis TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vectors (text TEXT PRIMARY KEY, vector BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS timings (stage TEXT, items INTEGER, seconds REAL);
        CREATE TABLE IF NOT EXISTS attempts (batch TEXT PRIMARY KEY, attempts INTEGER NOT NULL);
    """)
    bind(db, "corpus", manifest["corpus_sha256"])
    bind(db, "cases", manifest["cases_sha256"])
    bind(db, "upstream", PIN)
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES ('cache_id', ?)", (uuid.uuid4().hex,))
    return db


def bind(db, key, value):
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES (?, ?)", (key, value))
        existing, = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if existing != value:
            raise ValueError(f"Cache {key} mismatch: {existing} vs {value}")


def validate(a):
    for k in ("topic", "coarse_grained_category", "fine_grained_category", "sections", "keywords"):
        value = a[k]
        if k in ("sections", "keywords"):
            if not isinstance(value, list) or not value:
                raise ValueError(f"Missing {k}")
        else:
            value = [value]
        if any(not isinstance(s, str) or not s.strip() or s.strip() == "Error"
               or "analysis_failed" in s for s in value):
            raise ValueError(f"Invalid feature {k}: {value!r}")


def import_matching(db, missing, corpus, args):
    if not args.archive_corpus or not args.archive_analysis:
        raise ValueError("Provide both --archive-corpus and --archive-analysis")
    # Upstream BEIR corpora store title and text separately; only exact input matches qualify.
    matches = set()
    for r in read_lines(args.archive_corpus):
        key = str(r["_id"])
        if key in missing and r["text"] == corpus[key]:
            matches.add(key)
    count = 0
    with db:
        for r in read_lines(args.archive_analysis):
            key = str(r["_id"])
            if key in matches:
                validate(r["analysis"])
                db.execute("INSERT INTO docs VALUES (?, ?)", (key, json.dumps(r["analysis"])))
                count += 1
        bind(db, "archive_analysis", digest(args.archive_analysis))
    print(f"Imported {count} exact-source features; {len(missing) - count} still need extraction.")


def extract(db, ids, corpus, args):
    from transformers import AutoTokenizer
    from vllm import LLM
    from src.ranker.util import doc_analysis as author

    model = str(args.model_dir.resolve(strict=True))
    bind(db, "extractor", model)
    bind(db, "batch_size", str(args.batch_size))
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, seed=42)
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start:start + args.batch_size]
        texts = [corpus[i] for i in batch]
        t = time.monotonic()
        batch_id = hashlib.sha256("\n".join(batch).encode()).hexdigest()
        with db:
            db.execute("INSERT INTO attempts VALUES (?,1) ON CONFLICT(batch) DO UPDATE SET attempts=attempts+1", (batch_id,))
        attempt, = db.execute("SELECT attempts FROM attempts WHERE batch=?", (batch_id,)).fetchone()
        random.seed(int(batch_id[:8], 16) + attempt - 1)
        categories = author.extract_category_and_topic_batched(texts, llm, tokenizer)
        keywords = author.extract_keywords_batched(texts, llm, tokenizer)
        sections = author.extract_sections_batched(texts, llm, tokenizer)
        failed = []
        with db:
            for key, a, kw, sect in zip(batch, categories, keywords, sections, strict=True):
                a.update(keywords=kw, sections=sect)
                try:
                    validate(a)
                except (KeyError, ValueError):
                    failed.append(key)
                else:
                    db.execute("INSERT INTO docs VALUES (?, ?)", (key, json.dumps(a)))
            db.execute("INSERT INTO timings VALUES ('extract', ?, ?)", (len(batch), time.monotonic()-t))
        if failed:
            raise ValueError(f"Invalid extracted features for {failed}. Valid papers saved. Rerun extract to retry.")
        print(f"Extracted {min(start+len(batch), len(ids))}/{len(ids)} missing papers", flush=True)


def embed(db, ids, cases, args):
    from src.api.embed_batched.contriver import Contriever

    texts = {c["query"] for c in cases}
    for key in ids:
        row = db.execute("SELECT analysis FROM docs WHERE id=?", (key,)).fetchone()
        if row is None:
            raise ValueError(f"Run extraction first; missing paper {key}")
        a = json.loads(row[0])
        texts.update(a["sections"])
        texts.update(a["keywords"])
    todo = sorted(texts - {r[0] for r in db.execute("SELECT text FROM vectors")})
    model = str(args.model_dir.resolve(strict=True))
    bind(db, "embedder", model)
    if not todo:
        return
    encoder = Contriever(model_name=model)
    for start in range(0, len(todo), 1024):
        t = time.monotonic()
        batch = todo[start:start+1024]
        vectors = encoder(batch, batch_size=args.batch_size)
        with db:
            for s in batch:
                v = np.asarray(vectors[s], dtype="<f4")
                if v.shape != (768,) or not np.isfinite(v).all():
                    raise ValueError(f"Invalid Contriever vector for {s[:60]}")
                db.execute("INSERT INTO vectors VALUES (?, ?)", (s, v.tobytes()))
            db.execute("INSERT INTO timings VALUES ('embed', ?, ?)", (len(batch), time.monotonic()-t))
        print(f"Embedded {min(start+len(batch), len(todo))}/{len(todo)} missing texts", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "embed", "import"])
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--upstream", type=Path, help="Override the bundled CoRank source directory")
    p.add_argument("--model-dir", type=Path, help="Pinned local snapshot of Qwen or Contriever")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, help="First N cases for pilot")
    p.add_argument("--archive-corpus", type=Path)
    p.add_argument("--archive-analysis", type=Path)
    args = p.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error("Batch size and limit must be positive")
    if args.stage != "import" and not args.model_dir:
        p.error("--model-dir is required for this stage")
    sys.path.insert(0, str(upstream(args.upstream)))
    manifest, cases, corpus = load_prepared(args.prepared)
    cases = cases[:args.limit]
    ids = sorted({key for c in cases for key in c["candidates"]})
    db = open_cache(args.cache, manifest, create=True)
    try:
        missing = sorted(set(ids) - {r[0] for r in db.execute("SELECT id FROM docs")})
        if args.stage == "embed":
            embed(db, ids, cases, args)
        elif args.stage == "import":
            import_matching(db, set(missing), corpus, args)
        elif missing:
            extract(db, missing, corpus, args)
    finally:
        db.close()


if __name__ == "__main__":
    main()
