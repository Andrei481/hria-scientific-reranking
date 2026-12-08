import unittest
import argparse
from io import BytesIO
import json
import tempfile
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from features import BUNDLED, embed, extract, open_cache, upstream, validate
from prepare import cases_for, digest, write_json
from run import compact, infer, promote, run
from score import baseline_scores, check_stages, lit_metrics


class ProtocolTests(unittest.TestCase):
    def test_upstream_available_without_clone(self):
        root = upstream(BUNDLED)
        self.assertTrue((root / "LICENSE").is_file())
        self.assertTrue((root / "src/prerank/evaluator.py").is_file())

    def test_partial_zero_based_order(self):
        order, count = promote(["a", "b", "c"], "[2] > [2] > [99] > [0]")
        self.assertEqual((order, count), (["c", "a", "b"], 2))
        self.assertEqual(promote(["a", "b"], "unparseable"), (["a", "b"], 0))

    def test_second_stage_cannot_change_shortlist(self):
        pool = [str(n) for n in range(25)]
        check_stages(pool, pool, list(reversed(pool[:20])) + pool[20:])
        with self.assertRaises(ValueError):
            check_stages(pool, pool, pool[::-1])

    def test_saved_litsearch_retrieval(self):
        cases = cases_for("litsearch")
        self.assertEqual(len(cases), 597)
        recalls = [lit_metrics(c["candidates"], c["gold"])["R@20"] for c in cases]
        self.assertAlmostEqual(sum(recalls) / len(cases), 0.8050251256281408)

    def test_csfcube_unit_of_analysis(self):
        cases = cases_for("csfcube")
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({c["paper_id"] for c in cases}), 34)

    def test_feature_selection_and_failure_markers(self):
        a = dict(topic="topic", coarse_grained_category="coarse", fine_grained_category="fine",
                 sections=["near", "far"], keywords=["near", "far"])
        vectors = {"near": np.array([1., 0.]), "far": np.array([0., 1.])}
        self.assertEqual(compact("near", a, vectors.__getitem__), "coarse -> fine: topic -> near -> far, near")
        with self.assertRaises(ValueError):
            validate(dict(a, sections=["Error"]))

    def test_retained_finetuned_row(self):
        cases = cases_for("litsearch")
        scores = baseline_scores("litsearch", cases, "qwen3")["FT"]
        self.assertAlmostEqual(np.mean([r["R@20"] for r in scores.values()]), .79497487437)

    def test_completion_request_and_token_accounting(self):
        response = dict(choices=[dict(message={"content":"[1] > [0]"}, finish_reason="stop")],
                        usage=dict(prompt_tokens=27,completion_tokens=7))
        with patch("run.urlopen", return_value=BytesIO(json.dumps(response).encode())) as http:
            result = infer(dict(model="fixture",temperature=.1,endpoint="http://localhost/v1"),
                           "{query}\n{passages}", "q", ["first", "second"])
        request = http.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost/v1/chat/completions")
        payload = json.loads(request.data)
        self.assertEqual(payload["messages"], [dict(role="user",content="q\n[0] first\n[1] second")])
        self.assertEqual(result["usage"], response["usage"])

    def test_feature_pipeline_with_model_responses(self):
        sys.path.insert(0, str(upstream()))
        self.addCleanup(sys.path.pop, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            db = open_cache(path/"cache.sqlite", dict(cases_sha256="cases",corpus_sha256="texts"), create=True)
            try:
                args = argparse.Namespace(model_dir=path, batch_size=2)
                with patch.dict(sys.modules, {"vllm": Mock(), "transformers": Mock()}):
                    from src.ranker.util import doc_analysis as author
                    def replies(inputs, **kwargs):
                        if inputs[0].startswith(author.PARSE_KEYWORDS_TEMPLATE.split("{")[0]):
                            value = '["key"]'
                        elif inputs[0].startswith(author.PARSE_SECTIONS_TEMPLATE.split("{")[0]):
                            value = '["one","two","three"]'
                        elif inputs[0].startswith(author.PARSE_ANALYSIS_TEMPLATE.split("{")[0]):
                            value = '{"coarse_grained_category":"a","fine_grained_category":"b","topic":"t"}'
                        else:
                            value = "model analysis"
                        return [value] * len(inputs)
                    with patch.object(author, "llm_chat", side_effect=replies):
                        extract(db, ["paper"], {"paper":"document"}, args)
                module = Mock()
                module.Contriever.return_value.side_effect = lambda texts, batch_size: {
                    s: np.ones(768, dtype="<f4") for s in texts}
                with patch.dict(sys.modules, {"src.api.embed_batched.contriver": module}):
                    embed(db, ["paper"], [{"query":"query"}], args)
                    embed(db, ["paper"], [{"query":"query"}], args)
                self.assertEqual(module.Contriever.call_count, 1)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0], 5)
            finally:
                db.close()

    def test_restart_after_failed_fine_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pool = [str(i) for i in range(25)]
            case = dict(qid="test", query="q", candidates=pool, gold={"0": 1})
            (path/"cases.jsonl").write_text(json.dumps(case)+"\n")
            (path/"corpus.jsonl").write_text("\n".join(json.dumps(dict(_id=k,text=k)) for k in pool))
            meta = dict(dataset="fixture", cases_sha256=digest(path/"cases.jsonl"),
                        corpus_sha256=digest(path/"corpus.jsonl"))
            write_json(path/"manifest.json", meta)
            db = open_cache(path/"cache.sqlite", meta, create=True)
            with db:
                db.execute("INSERT INTO meta VALUES ('embedder', 'fixture')")
                db.execute("INSERT INTO vectors VALUES ('q', ?)", (np.ones(768,dtype="<f4").tobytes(),))
                a = dict(coarse_grained_category="c", fine_grained_category="f",topic="t",sections=["q"],keywords=["q"])
                db.executemany("INSERT INTO docs VALUES (?,?)", [(k,json.dumps(a)) for k in pool])
            db.close()
            args = argparse.Namespace(prepared=path,cache=path/"cache.sqlite",out=path/"run",
                                      upstream=None,endpoint="http://localhost/v1",
                                      model="fixture", model_revision="fixture", temperature=0.1,limit=None)
            reply = dict(response="[2] > [1]", seconds=.1, usage=None, finish_reason="stop")
            with patch("run.infer", side_effect=[dict(reply), TimeoutError()]):
                with self.assertRaises(TimeoutError):
                    run(args)
            with patch("run.infer", return_value=dict(reply)) as inference:
                run(args)
                run(args)
                self.assertEqual(inference.call_count, 1)
            result = json.loads((args.out/"test.json").read_text())
            check_stages(pool, result["coarse"], result["final"])
            self.assertEqual(result["final"][:3], ["0","1","2"])
            args.temperature = 0.
            with self.assertRaisesRegex(ValueError, "settings changed"):
                run(args)


if __name__ == "__main__":
    unittest.main()
