"""Run one stage of the retained GTE notebooks for a specified parent manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "resources"
NOTEBOOKS = RES / "New folder/ranking_pretrained_compact_baseline"
STAGES = {"train": "01", "lit": "02", "csf": "03"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true", help="Compile adapted notebook without GPU execution")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    data = json.loads(manifest.read_text())
    out = args.out.resolve() / f"b{data['budget']}-s{data['seed']}"
    os.environ["RANKING_PRETRAINED_COMPACT_ARTIFACT_DIR"] = str(out)
    os.chdir(RES)
    notebook = next(NOTEBOOKS.glob(STAGES[args.stage] + "_*.ipynb"))
    cells = ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    script = "\n\n".join(cells)

    def replace(old, new):
        nonlocal script
        if script.count(old) != 1:
            raise ValueError(f"Unexpected notebook version at {old!r}")
        script = script.replace(old, new)

    # Every checkpoint and evaluator filename identifies the actual training seed.
    script = script.replace("seed3407", f"seed{data['seed']}")
    if args.stage == "train":
        replace("SEED = 3407", f"SEED = {data['seed']}")
        replace("train_dataset = Dataset.from_dict", """assert actual_supervision_sha256 == subset["full_sha256"]
rows = [rows[i] for i in subset["indices"]]
assert len(rows) == subset["lists"]
train_dataset = Dataset.from_dict""")
        replace('"training_examples": len(train_dataset),', '''"training_examples": len(train_dataset),
    "parent_budget": subset["budget"],
    "subset_manifest": str(manifest),
    "subset_manifest_sha256": manifest_hash,
    "optimizer_steps": trainer.state.global_step,''')
    if args.stage == "lit":
        for retriever in ("bm25", "grit", "qwen3"):
            filename = f"LitSearch.title_abstract.{retriever}.jsonl"
            replace(f'REPO_ROOT / "{filename}"', f'REPO_ROOT / "LitSearch/results/retrieval/{filename}"')
    code = compile(script, str(notebook), "exec")
    if args.check:
        return
    exec(code, {"__name__": "__main__", "subset": data, "manifest": manifest,
                "manifest_hash": hashlib.sha256(manifest.read_bytes()).hexdigest()})

if __name__ == "__main__":
    main()
