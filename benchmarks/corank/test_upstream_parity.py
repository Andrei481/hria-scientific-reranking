"""Compare the production runner with a normal import of the pinned authors' class."""
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from features import BUNDLED, open_cache, upstream
from prepare import digest, write_json
from run import run


class OfficialParity(unittest.TestCase):
    def test_production_prompts_checkpoints_and_final_order(self):
        explicit = os.environ.get("CORANK_SRC")
        root = upstream(Path(explicit) if explicit else None)
        sys.path.insert(0, str(root))
        self.addCleanup(sys.path.pop, 0)
        # Native reference import. Only the unused GPU imports and hosted I/O are mocked.
        modules = {name: Mock() for name in (
            "transformers", "vllm", "vllm.sampling_params", "src.api.llm_online.chat",
            "src.api.llm_batched.constrained_beam_search")}
        with patch.dict(sys.modules, modules):
            from src.reranker import vanilla_llama8_reranker as official
            for size, replies in [(100, ["[99] > [2] > [99] > [999]", "[4] > [0] > [19]"]),
                                  (253, ["[252] > [0]", "unparseable"]), (88, ["", "[19]"])]:
                with self.subTest(pool_size=size), tempfile.TemporaryDirectory() as tmp:
                    self.compare(official, Path(tmp), size, replies)

    def compare(self, official, path, size, replies):
        ids = [f"d{i}" for i in range(size)]
        docs = {key: f"Document {key}" for key in ids}
        features = {key: dict(coarse_grained_category="C", fine_grained_category="F",
                              topic=key, sections=["x", "y"], keywords=list("abcdefg"))
                    for key in ids}
        rng = np.random.default_rng(42)
        vectors = {key: rng.normal(size=5).astype("<f4") for key in ["q", "x", "y", *"abcdefg"]}
        case = dict(qid="qid", query="q", candidates=ids, gold={ids[-1]: 1})
        (path / "cases.jsonl").write_text(json.dumps(case))
        (path / "corpus.jsonl").write_text("\n".join(
            json.dumps(dict(_id=key, text=text)) for key, text in docs.items()))
        manifest = dict(dataset="fixture", cases_sha256=digest(path / "cases.jsonl"),
                        corpus_sha256=digest(path / "corpus.jsonl"))
        write_json(path / "manifest.json", manifest)
        args = Namespace(prepared=path, cache=path / "cache.sqlite", out=path / "run",
                         upstream=BUNDLED, endpoint="http://localhost/v1", model="fixture",
                         model_revision="fixture", temperature=.1, limit=None)
        with closing(open_cache(args.cache, manifest, create=True)) as db, db:
            db.execute("INSERT INTO meta VALUES ('embedder', 'fixture')")
            db.executemany("INSERT INTO vectors VALUES (?,?)",
                           [(s, v.tobytes()) for s, v in vectors.items()])
            db.executemany("INSERT INTO docs VALUES (?,?)",
                           [(key, json.dumps(a)) for key, a in features.items()])

        payloads = [BytesIO(json.dumps({"choices": [{"message": {"content": reply},
                                                    "finish_reason": "stop"}]}).encode())
                    for reply in replies]
        with patch("run.urlopen", side_effect=payloads) as http:
            run(args)
        self.assertEqual(http.call_count, 2)
        coarse = json.loads((args.out / "coarse/qid.json").read_text())
        final = json.loads((args.out / "qid.json").read_text())

        scores = {"qid": {key: size-1-i for i, key in enumerate(ids)}}
        for i, (stage, n, data) in enumerate([(f"identifier_llama8_form3_{size}", size, features),
                                               ("hirank_llama8_20", 20, docs)]):
            previous_max = max(scores["qid"].values())
            model = official.Vanilla_llama8_Reranker(n, 42, .1)
            with patch.object(model, "get_text2embed", return_value=vectors), \
                    patch.object(official, "chat", return_value=[replies[i]]) as reference:
                scores = model.rerank({"qid": "q"}, data, scores, reranking_strategy=stage)
            request = json.loads(http.call_args_list[i].args[0].data)
            self.assertEqual(request["messages"][0]["content"], reference.call_args.args[0][0])
            record = coarse if i == 0 else final["fine"]
            self.assertEqual(record["response"], replies[i])
            self.assertEqual(record["parsed"], sum(s > previous_max for s in scores["qid"].values()))
            if i == 0:
                self.assertEqual(coarse["scores"], scores["qid"])
            order = sorted(scores["qid"], key=scores["qid"].get, reverse=True)
            self.assertEqual(final["coarse" if i == 0 else "final"], order)
