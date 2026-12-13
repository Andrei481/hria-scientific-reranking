"""Local OpenAI-compatible runner for the matched CoRank Form 3 experiment."""
import __future__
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

from features import open_cache, upstream
from prepare import PIN, digest, load_prepared, write_json


def official_llama(root, chat):
    """Load the pinned CPU ranking path with a local chat transport.

    Both files run in one private namespace. Skip only the eager GPU/hosted
    imports and the import of helpers already loaded there. The upstream class,
    functions and constants are executed as written in the hash-verified files.
    """
    directory = root / "src/reranker"
    namespace = {"__name__": "corank_matched_llama8", "chat": chat}
    skip_imports = {
        "llm_base.py": {"vllm", "vllm.sampling_params", "transformers",
                        "src.api.llm_batched.constrained_beam_search"},
        "vanilla_llama8_reranker.py": {"src.api.llm_online.chat", "src.reranker.llm_base"},
    }
    for filename, omitted in skip_imports.items():
        source = directory / filename
        tree = ast.parse(source.read_bytes(), filename=str(source))
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module in omitted)]
        # llm_base annotates unrelated rankers with GPU-only types.
        exec(compile(tree, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace["Vanilla_llama8_Reranker"]


def infer(config, prompt, temperature):
    payload = dict(model=config["model"], messages=[dict(role="user", content=prompt)],
                   temperature=temperature, top_p=config["top_p"], max_tokens=config["max_tokens"])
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


class MatchedLlama:
    def __init__(self, root, config):
        self.config = config
        self.ranker_type = official_llama(root, self.chat)

    def chat(self, prompts, *, temperature, seed, model_name):
        # One query per upstream call gives each stage an independent checkpoint.
        try:
            prompt, = prompts
            self.completion = infer(self.config, prompt, temperature)
            return [self.completion["response"]]
        except Exception as exc:
            self.transport_error = exc
            raise

    def stage(self, case, docs, scores, strategy, depth, vectors=None):
        self.completion = None
        self.transport_error = None
        model = self.ranker_type(depth, self.config["seed"], self.config["temperature"], max_retry=0)
        if vectors is not None:
            model.get_text2embed = lambda dataset_name: vectors
        qid = case["qid"]
        previous_max = max(scores.values())
        ranked = model.rerank({qid: case["query"]}, docs, {qid: scores.copy()},
                              reranking_strategy=strategy)[qid]
        # The authors catch transport errors and substitute an empty response.
        # Preserve the distinction between an outage and an actual empty model reply.
        if self.transport_error is not None:
            raise self.transport_error
        order = sorted(ranked, key=ranked.get, reverse=True)
        parsed = sum(score > previous_max for score in ranked.values())
        return dict(self.completion, parsed=parsed, scores=ranked, order=order)


def run(args):
    manifest, cases, corpus = load_prepared(args.prepared)
    root = upstream(args.upstream)
    with closing(open_cache(args.cache, manifest)) as db:
        run_cases(args, manifest, cases, corpus, root, db)


def run_cases(args, manifest, cases, corpus, root, db):
    meta = dict(db.execute("SELECT key,value FROM meta"))
    if "embedder" not in meta:
        raise ValueError("Run the embedding stage before inference")
    config = dict(dataset=manifest["dataset"], cases=manifest["cases_sha256"],
                  corpus=manifest["corpus_sha256"], cache_id=meta["cache_id"],
                  extractor=meta.get("extractor"), archive=meta.get("archive_analysis"),
                  embedder=meta["embedder"], upstream=PIN,
                  runner=digest(Path(__file__)), model=args.model, model_revision=args.model_revision,
                  endpoint=args.endpoint.rstrip("/"), temperature=args.temperature, seed=42,
                  ranker="Vanilla_llama8_Reranker", request_seed=None,
                  top_p=0.95, max_tokens=500, fine_depth=20)
    llama = MatchedLlama(root, config)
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
        qid, pool = c["qid"], c["candidates"]
        final_file = args.out / f"{qid}.json"
        if final_file.exists():
            continue
        checkpoint = args.out / "coarse" / f"{qid}.json"
        if checkpoint.exists():
            stage = json.loads(checkpoint.read_text(encoding="utf-8"))
        else:
            analyses = {}
            vectors = {c["query"]: vector(c["query"])}
            for key in pool:
                row = db.execute("SELECT analysis FROM docs WHERE id=?", (key,)).fetchone()
                if row is None:
                    raise ValueError(f"Missing paper {key}; extend feature extraction to this case.")
                analysis = analyses[key] = json.loads(row[0])
                for text in analysis["sections"] + analysis["keywords"]:
                    vectors[text] = vector(text)
            # Only order is available for every pool. Unique scores preserve it exactly.
            scores = {key: len(pool) - 1 - i for i, key in enumerate(pool)}
            stage = llama.stage(c, analyses, scores, f"identifier_llama8_form3_{len(pool)}",
                                len(pool), vectors)
            write_json(checkpoint, stage)
        coarse = stage["order"]
        n = min(len(coarse), config["fine_depth"])
        fine = llama.stage(c, corpus, stage["scores"], f"hirank_llama8_{n}", n)
        final = fine.pop("order")
        fine.pop("scores")
        write_json(final_file, dict(qid=qid, candidates=pool, coarse=coarse,
                                    final=final, coarse_parsed=stage["parsed"], fine=fine))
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
