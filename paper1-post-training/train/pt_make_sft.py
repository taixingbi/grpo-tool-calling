"""Paper 1 / PT-D, PT-E: training inputs for both candidate representations (CPU, deterministic).

  python paper1-post-training/train/pt_make_sft.py
For REP in {R_id, R_name} (Baseline prompt conditions, routing/conditions.py; the representation actually used is chosen
on dev from the frozen base model inside the GPU window, D-073):
  data/processed/pt/sft_<REP>.train.jsonl.gz   pre-tokenised rows {sample_id, input_ids, labels}: prompt tokens masked
                                               (-100), the completion "<identifier><|im_end|>" supervised
  data/processed/pt/val_<REP>/val_dev.jsonl.gz 300 dev rows for the SFT validation loss (dev only, never test)
  data/processed/pt/grpo_<REP>.jsonl           GRPO prompt pool {id, prompt, candidates, gold, label, cond, track}
The completion is exactly the decision the evaluator parses: the identifier of the gold tool, or NO_CALL.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import NO_CALL  # noqa: E402

PT = ROOT / "data/processed/pt"
REPS = ("R_id", "R_name")
MAX_LEN = 2048


def target(ex, cond):
    if ex["label"] == "no_call":
        return NO_CALL
    inv = {v: k for k, v in C.identifiers(ex, cond).items()}
    return inv[ex["gold"][0]]


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    load = lambda s: [json.loads(l) for l in open(PT / f"{s}.jsonl")]  # noqa: E731
    sft, grpo, dev = load("train_sft"), load("train_grpo"), load("dev")
    rng = random.Random(51001)
    val = rng.sample(dev, 300)
    man = {}
    for rep in REPS:
        def rows(items):
            out, dropped = [], 0
            for ex in items:
                p = C.render(tok, ex, rep)
                pid = tok(p, add_special_tokens=False)["input_ids"]
                cid = tok(target(ex, rep), add_special_tokens=False)["input_ids"] + [eot]
                if len(pid) + len(cid) > MAX_LEN:
                    dropped += 1
                    continue
                out.append({"sample_id": ex["id"], "input_ids": pid + cid, "labels": [-100] * len(pid) + cid})
            return out, dropped
        tr, d1 = rows(sft)
        va, d2 = rows(val)
        for r in tr[:200]:
            sup = [i for i, l in zip(r["input_ids"], r["labels"]) if l != -100]
            assert sup and sup[-1] == eot
        p = PT / f"sft_{rep}.train.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for r in tr:
                f.write(json.dumps(r) + "\n")
        vd = PT / f"val_{rep}"
        vd.mkdir(exist_ok=True)
        with gzip.open(vd / "val_dev.jsonl.gz", "wt") as f:
            for r in va:
                f.write(json.dumps(r) + "\n")
        gp = PT / f"grpo_{rep}.jsonl"
        with open(gp, "w") as f:
            for ex in grpo:
                f.write(json.dumps({"id": ex["id"], "prompt": C.render(tok, ex, rep), "candidates": ex["candidates"], "gold": ex["gold"],
                                    "label": ex["label"], "cond": rep, "track": ex["track"]}) + "\n")
        lens = [len(r["input_ids"]) for r in tr]
        man[rep] = {"sft_rows": len(tr), "sft_dropped_over_len": d1, "val_rows": len(va), "grpo_prompts": len(grpo),
                    "sft_tokens_total": sum(lens), "sft_supervised_tokens": sum(sum(l != -100 for l in r["labels"]) for r in tr),
                    "max_len": max(lens), "mean_len": round(sum(lens) / len(lens), 1),
                    "sha256": {"sft": hashlib.sha256(p.read_bytes()).hexdigest(), "grpo": hashlib.sha256(gp.read_bytes()).hexdigest()}}
        print(rep, man[rep])
    (ROOT / "data/manifests/derived/pt_train_inputs.json").write_text(json.dumps(man, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
