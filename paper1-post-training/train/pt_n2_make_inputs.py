"""Paper 1 / N3, N4 (D-085): tokenised training inputs from the N2 data (CPU, deterministic).

  python paper1-post-training/train/pt_n2_make_inputs.py
R_name interface (the Paper 1 prompt), Qwen2.5 tokenizer; completion "<tool name or NO_CALL><|im_end|>" supervised.
max length 3,072 (K = 100 prompts are about 2,100-2,400 tokens). Writes data/processed/pt/n2/sft_{hn,ctrl,hn_cur}.train.jsonl.gz
(order preserved: the curriculum file must not be shuffled at training time), val_n2/val_dev.jsonl.gz (300 N2-dev items),
grpo_pool_hn.jsonl (rendered prompts), and data/manifests/derived/pt_n2_inputs.json.
"""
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
from pt_make_sft import target  # noqa: E402

N2 = ROOT / "data/processed/pt/n2"
MAXLEN = 3072


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    eot = tok.convert_tokens_to_ids("<|im_end|>")

    def rows(items):
        out = []
        for ex in items:
            pid = tok(C.render(tok, ex, "R_name"), add_special_tokens=False)["input_ids"]
            cid = tok(target(ex, "R_name"), add_special_tokens=False)["input_ids"] + [eot]
            assert len(pid) + len(cid) <= MAXLEN, (ex["id"], len(pid))
            out.append({"sample_id": ex["id"], "input_ids": pid + cid, "labels": [-100] * len(pid) + cid})
        return out
    man = {"decision": "D-085", "max_len": MAXLEN, "files": {}}
    for name, fn in (("hn", "train_hn"), ("ctrl", "train_ctrl"), ("hn_cur", "train_hn_cur")):
        items = [json.loads(l) for l in open(N2 / f"{fn}.jsonl")]
        rs = rows(items)
        p = N2 / f"sft_{name}.train.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        L = [len(r["input_ids"]) for r in rs]
        man["files"][p.name] = {"rows": len(rs), "tokens_total": sum(L), "mean_len": round(sum(L) / len(L), 1), "max_len": max(L),
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    dev = [json.loads(l) for l in open(N2 / "dev.jsonl")]
    val = random.Random(85002).sample(dev, 300)
    (N2 / "val_n2").mkdir(exist_ok=True)
    with gzip.open(N2 / "val_n2/val_dev.jsonl.gz", "wt") as f:
        for r in rows(val):
            f.write(json.dumps(r) + "\n")
    pool = [json.loads(l) for l in open(N2 / "grpo_pool_hn.jsonl")]
    gp = N2 / "grpo_pool_hn_rendered.jsonl"
    with open(gp, "w") as f:
        for ex in pool:
            f.write(json.dumps({"id": ex["id"], "prompt": C.render(tok, ex, "R_name"), "candidates": ex["candidates"], "gold": ex["gold"],
                                "label": ex["label"], "cond": "R_name", "track": ex["track"], "k": ex["k"]}) + "\n")
    man["files"][gp.name] = {"prompts": len(pool), "sha256": hashlib.sha256(gp.read_bytes()).hexdigest()}
    (ROOT / "data/manifests/derived/pt_n2_inputs.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
