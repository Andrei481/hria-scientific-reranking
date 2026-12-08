"""Compare the local adapter with the official Llama-8B reranker on fixed completions."""
import json
import os
import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from features import upstream
from run import compact, infer, promote, template_from


CLONE = Path(os.environ.get("CORANK_SRC", Path(__file__).resolve().parent / "work/upstream"))


@unittest.skipUnless((CLONE / "src/reranker/vanilla_llama8_reranker.py").is_file(),
                     "requires the official CoRank checkout")
class OfficialParity(unittest.TestCase):
    def test_coarse_and_fine_passes(self):
        root = upstream(CLONE)
        sys.path.insert(0, str(root))
        self.addCleanup(sys.path.pop, 0)
        # The ranking code runs unchanged. Substitute only unused GPU imports and the transport.
        modules = {name: Mock() for name in (
            "transformers", "vllm", "vllm.sampling_params", "src.api.llm_online.chat",
            "src.api.llm_batched.constrained_beam_search")}
        with patch.dict(sys.modules, modules):
            from src.reranker import vanilla_llama8_reranker as official
            ids = [f"d{i}" for i in range(25)]
            docs = {key: f"Document {key}" for key in ids}
            features = {key: dict(coarse_grained_category="C", fine_grained_category="F",
                                  topic=key, sections=["x", "y"], keywords=list("abcdefg"))
                        for key in ids}
            rng = np.random.default_rng(42)
            vectors = {key: rng.normal(size=5) for key in ["q", "x", "y", *"abcdefg"]}
            scores = {"qid": {key: 100-i for i, key in enumerate(ids)}}
            order = ids
            for name, n, data, reply in [
                ("identifier_llama8_form3_25", 25, features, "[24] > [2] > [24] > [31]"),
                ("hirank_llama8_20", 20, docs, "[4] > [0] > [19]"),
            ]:
                model = official.Vanilla_llama8_Reranker(n, 42, .1)
                with patch.object(model, "get_text2embed", return_value=vectors), \
                        patch.object(official, "chat", return_value=[reply]) as author_chat:
                    scores = model.rerank({"qid":"q"}, data, scores, reranking_strategy=name)
                top = order[:n]
                texts = ([compact("q", features[k], vectors.__getitem__) for k in top]
                         if data is features else [docs[k] for k in top])
                payload = {"choices":[{"message":{"content":reply}, "finish_reason":"stop"}]}
                with patch("run.urlopen", return_value=BytesIO(json.dumps(payload).encode())) as local_chat:
                    local = infer(dict(endpoint="http://localhost/v1", model="fixture", temperature=.1),
                                  template_from(root), "q", texts)
                local_prompt = json.loads(local_chat.call_args.args[0].data)["messages"][0]["content"]
                self.assertEqual(local_prompt, author_chat.call_args.args[0][0])
                order = promote(top, local["response"])[0] + order[n:]
                self.assertEqual(order, sorted(scores["qid"], key=scores["qid"].get, reverse=True))
