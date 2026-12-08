"""Local OpenAI-compatible runner for the matched CoRank Form 3 experiment."""
import argparse
import ast
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from features import open_cache, upstream
from prepare import PIN, digest, load_prepared, write_json


def template_from(root):
    source = (root / "src/reranker/llm_base.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                t.id == "PROMPT_DOC_INDEX" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Cannot locate the authors' PROMPT_DOC_INDEX")


def compact(query, analysis, vector):
    # Mirror closest_form3, including ascending similarity within the top five keywords.
    q = vector(query).reshape(1, -1)
    sections, words = analysis["sections"], analysis["keywords"]
    section = sections[np.argmax(cosine_similarity(q, [vector(s) for s in sections])[0])]
    scores = cosine_similarity(q, [vector(s) for s in words])[0]
    keywords = ", ".join(words[i] for i in np.argsort(scores)[-5:])
    return (f"{analysis['coarse_grained_category']} -> {analysis['fine_grained_category']}: "
            f"{analysis['topic']} -> {section} -> {keywords}")


def promote(ids, response):
    # Upstream accepts zero-based indices separated by " > ". Unmentioned items retain order.
    try:
        indices = [int(x.strip("[]")) for x in response.strip().split(" > ") if x.strip("[]")]
    except ValueError:
        indices = []
    emitted = list(dict.fromkeys(i for i in indices if 0 <= i < len(ids)))
    seen = set(emitted)
    return [ids[i] for i in emitted] + [v for i, v in enumerate(ids) if i not in seen], len(emitted)


def infer(config, template, query, texts):
    prompt = template.format(num=len(texts), query=query,
                             passages="\n".join(f"[{i}] {s}" for i, s in enumerate(texts)))
    payload = dict(model=config["model"], messages=[dict(role="user", content=prompt)],
                   temperature=config["temperature"], seed=42, top_p=0.95, max_tokens=500)
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("CORANK_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    request = Request(config["endpoint"] + "/chat/completions",
                      data=json.dumps(payload).encode(), headers=headers)
    start = time.monotonic()
    with urlopen(request, timeout=600) as reply:
        data = json.load(reply)
    choice = data["choices"][0]
    raw = choice["message"]["content"]
    if not isinstance(raw, str) or choice.get("finish_reason") not in ("stop", "length"):
        raise ValueError(f"Unusable completion, finish_reason={choice.get('finish_reason')}")
    return dict(response=raw, seconds=time.monotonic()-start, usage=data.get("usage"),
                finish_reason=choice["finish_reason"])


def run(args):
    manifest, cases, corpus = load_prepared(args.prepared)
    root = upstream(args.upstream)
    template = template_from(root)
    with closing(open_cache(args.cache, manifest)) as db:
        run_cases(args, manifest, cases, corpus, template, db)


def run_cases(args, manifest, cases, corpus, template, db):
    meta = dict(db.execute("SELECT key,value FROM meta"))
    if "embedder" not in meta:
        raise ValueError("Run the embedding stage before inference")
    config = dict(dataset=manifest["dataset"], cases=manifest["cases_sha256"],
                  corpus=manifest["corpus_sha256"], cache_id=meta["cache_id"],
                  extractor=meta.get("extractor"), archive=meta.get("archive_analysis"),
                  embedder=meta["embedder"], upstream=PIN,
                  runner=digest(Path(__file__)), model=args.model, model_revision=args.model_revision,
                  endpoint=args.endpoint.rstrip("/"), temperature=args.temperature, seed=42,
                  top_p=0.95, max_tokens=500, fine_depth=20)
    manifest_path = args.out / "run.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != config:
            raise ValueError("Run settings changed. Use a new output directory.")
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Run directory already contains files without its manifest.")
    else:
        write_json(manifest_path, config)

    @lru_cache(maxsize=16000)
    def vector(s):
        row = db.execute("SELECT vector FROM vectors WHERE text=?", (s,)).fetchone()
        if row is None:
            raise ValueError(f"Missing vector; extend --limit in features.py embed: {s[:65]}")
        return np.frombuffer(row[0], dtype="<f4")

    for c in cases[:args.limit]:
        qid, query, pool = c["qid"], c["query"], c["candidates"]
        final_file = args.out / f"{qid}.json"
        if final_file.exists():
            continue
        checkpoint = args.out / "coarse" / f"{qid}.json"
        if checkpoint.exists():
            stage = json.loads(checkpoint.read_text(encoding="utf-8"))
        else:
            texts = []
            for key in pool:
                row = db.execute("SELECT analysis FROM docs WHERE id=?", (key,)).fetchone()
                if row is None:
                    raise ValueError(f"Missing paper {key}; extend feature extraction to this case.")
                texts.append(compact(query, json.loads(row[0]), vector))
            stage = infer(config, template, query, texts)
            stage["order"], stage["parsed"] = promote(pool, stage["response"])
            write_json(checkpoint, stage)
        coarse = stage["order"]
        n = min(len(coarse), config["fine_depth"])
        fine = infer(config, template, query, [corpus[k] for k in coarse[:n]])
        top, fine["parsed"] = promote(coarse[:n], fine["response"])
        write_json(final_file, dict(qid=qid, candidates=pool, coarse=coarse,
                                    final=top + coarse[n:], coarse_parsed=stage["parsed"], fine=fine))
        print(f"{qid}: emitted {stage['parsed']}/{len(pool)} coarse, {fine['parsed']}/{n} fine", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "cache", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--upstream", type=Path, help="Override the bundled CoRank source directory")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="corank-llama8")
    p.add_argument("--model-revision", required=True, help="Actual served Llama snapshot SHA")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    run(args)
