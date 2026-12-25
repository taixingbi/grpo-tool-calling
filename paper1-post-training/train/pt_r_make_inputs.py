"""Paper 1 / PT-R3, PT-R5 (D-078): training inputs for the replication session (CPU, deterministic).

  python paper1-post-training/train/pt_r_make_inputs.py
1. Exposure-matched SFT (PT-R3). GRPO-C (seed 42, frozen pt_grpo.yaml) visits the GRPO pool in the order
   random.Random(42).shuffle(range(3000)), 8 prompts per step. sft_R_name_P1200 holds exactly the 1,200 prompts of GRPO
   steps 1-150 and sft_R_name_P2400 the 2,400 prompts of steps 1-300, each with the same rendered prompt GRPO saw and the
   gold decision as the completion (one SFT epoch = the same prompts GRPO saw, once each, with labels instead of rollouts).
2. Second model family (PT-R5): IBM Granite 3.1 2B Instruct (pinned revision). The same items (train_sft, the 300 dev
   validation rows, the GRPO pool) rendered with Granite's own chat template under the same R_name routing prompt;
   completion "<identifier><|end_of_text|>".
Writes data/processed/pt/{sft_R_name_P1200,sft_R_name_P2400,sft_R_name_granite}.train.jsonl.gz,
val_R_name_granite/val_dev.jsonl.gz, grpo_R_name_granite.jsonl and data/manifests/derived/pt_r_inputs.json.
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
sys.path.insert(0, str(ROOT / "paper1-post-training/train"))
from routing import conditions as C  # noqa: E402
from pt_make_sft import MAX_LEN, target  # noqa: E402

PT = ROOT / "data/processed/pt"
REP = "R_name"
GRANITE = ("ibm-granite/granite-3.1-2b-instruct", "bbc2aed595bd38bd770263dc3ab831db9794441d")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_gz(p, rows):
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def sft_rows(tok, eot, items, prompt_of):
    out = []
    for ex in items:
        pid = tok(prompt_of(ex), add_special_tokens=False)["input_ids"]
        cid = tok(target(ex, REP), add_special_tokens=False)["input_ids"] + [eot]
        assert len(pid) + len(cid) <= MAX_LEN
        out.append({"sample_id": ex["id"], "input_ids": pid + cid, "labels": [-100] * len(pid) + cid})
    return out


def stats(rows):
    lens = [len(r["input_ids"]) for r in rows]
    return {"rows": len(rows), "tokens_total": sum(lens), "supervised_tokens": sum(sum(l != -100 for l in r["labels"]) for r in rows),
            "mean_len": round(sum(lens) / len(lens), 1), "max_len": max(lens)}


def main() -> int:
    from transformers import AutoTokenizer
    frozen = json.loads((ROOT / "data/manifests/derived/pt_train_inputs.json").read_text())[REP]["sha256"]
    gp = PT / f"grpo_{REP}.jsonl"
    assert sha(gp) == frozen["grpo"], "GRPO pool differs from the frozen training input"
    pool = [json.loads(l) for l in open(gp)]
    man = {"decision": "D-078", "grpo_pool_sha256": frozen["grpo"]}
    # ---- 1. exposure-matched SFT on the GRPO-C seed-42 prompt sequence
    qtok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    order = list(range(len(pool)))
    random.Random(42).shuffle(order)                     # == grpo_routing.py with seed 42
    for n in (1200, 2400):
        items = [pool[i] for i in order[:n]]
        rows = sft_rows(qtok, qtok.convert_tokens_to_ids("<|im_end|>"), items, lambda ex: ex["prompt"])
        p = PT / f"sft_{REP}_P{n}.train.jsonl.gz"
        write_gz(p, rows)
        man[f"P{n}"] = {"grpo_steps_matched": n // 8, "file": p.name, "sha256": sha(p), "first_ids": [r["sample_id"] for r in rows[:3]],
                        "by_label": {l: sum(e["label"] == l for e in items) for l in ("tool", "no_call")}, **stats(rows)}
    # ---- 2. Granite inputs (same items, Granite chat template)
    gtok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/granite31_2b_tokenizer"))
    geot = gtok.convert_tokens_to_ids("<|end_of_text|>")
    load = lambda s: [json.loads(l) for l in open(PT / f"{s}.jsonl")]  # noqa: E731
    sft, grpo, dev = load("train_sft"), load("train_grpo"), load("dev")
    val = random.Random(51001).sample(dev, 300)          # == pt_make_sft.py (the same 300 dev validation rows)
    render = lambda ex: C.render(gtok, ex, REP)          # noqa: E731
    tr = sft_rows(gtok, geot, sft, render)
    va = sft_rows(gtok, geot, val, render)
    p = PT / f"sft_{REP}_granite.train.jsonl.gz"
    write_gz(p, tr)
    vd = PT / f"val_{REP}_granite"
    vd.mkdir(exist_ok=True)
    write_gz(vd / "val_dev.jsonl.gz", va)
    gq = PT / f"grpo_{REP}_granite.jsonl"
    with open(gq, "w") as f:
        for ex in grpo:
            f.write(json.dumps({"id": ex["id"], "prompt": render(ex), "candidates": ex["candidates"], "gold": ex["gold"],
                                "label": ex["label"], "cond": REP, "track": ex["track"]}) + "\n")
    assert [json.loads(l)["id"] for l in open(gq)] == [e["id"] for e in pool]
    man["granite"] = {"model": GRANITE[0], "revision": GRANITE[1], "eot": "<|end_of_text|>",
                      "sft": {"file": p.name, "sha256": sha(p), **stats(tr)}, "val": {"sha256": sha(vd / "val_dev.jsonl.gz"), **stats(va)},
                      "grpo": {"file": gq.name, "sha256": sha(gq), "prompts": len(grpo)},
                      "example_prompt_prefix": render(sft[0])[:160]}
    (ROOT / "data/manifests/derived/pt_r_inputs.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: (v if k != "granite" else {kk: vv for kk, vv in v.items() if kk != "example_prompt_prefix"}) for k, v in man.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
