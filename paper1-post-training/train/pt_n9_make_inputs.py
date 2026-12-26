"""Paper 1 / N9 (D-092): tokenised training inputs for every N9 arm (CPU, deterministic).

  <venv with transformers>/bin/python paper1-post-training/train/pt_n9_make_inputs.py
R_name prompt (the Paper 1 / N2 prompt), Qwen2.5 tokenizer. Each row:
  prompt   prompt token ids
  cands    for tool rows: every candidate's completion "<name><|im_end|>" in candidate order; for NO_CALL rows: ["NO_CALL<|im_end|>"]
  gold_c   index of the gold completion; neg_c: indices of the item's loss negatives (E2's InfoNCE set)
The SFT target (cands[gold_c]) is token-identical to the N2 SFT completion (asserted on the NO_CALL rows against
sft_hn.train.jsonl.gz). Writes data/processed/pt/n9/n9_train.inputs.jsonl.gz (all arms), n9_val.inputs.jsonl.gz
(128 N9-dev items, training-loss monitor only) and data/manifests/derived/pt_n9_inputs.json (lengths, token budgets).
"""
import collections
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
from routing.core import NO_CALL  # noqa: E402

N9 = ROOT / "data/processed/pt/n9"
MAXLEN = 3584


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731

    def row(ex):
        p = enc(C.render(tok, ex, "R_name"))
        if ex["label"] != "tool":
            return {"sample_id": ex["id"], "label": "no_call", "k": ex["k"], "prompt": p, "cands": [enc(NO_CALL) + [eot]], "gold_c": 0, "neg_c": []}
        inv = {v: k for k, v in C.identifiers(ex, "R_name").items()}
        tids = [c["tool_id"] for c in ex["candidates"]]
        cands = [enc(inv[t]) + [eot] for t in tids]
        assert len({tuple(c) for c in cands}) == len(cands), ex["id"]
        gi = tids.index(ex["gold"][0])
        neg = [tids.index(t) for t in ex["n9"]["loss_negatives"]]
        return {"sample_id": ex["id"], "label": "tool", "k": ex["k"], "density": ex["n9"]["density"], "prompt": p, "cands": cands,
                "gold_c": gi, "neg_c": neg}
    man = {"decision": "D-092", "max_len": MAXLEN, "files": {}}
    train = [row(json.loads(l)) for l in open(N9 / "train.jsonl")]
    # NO_CALL rows must equal the N2 SFT rows token for token
    n2 = {}
    with gzip.open(ROOT / "data/processed/pt/n2/sft_hn.train.jsonl.gz", "rt") as f:
        for l in f:
            r = json.loads(l)
            n2[r["sample_id"].replace("n2.train_hn.", "n9.train.")] = r["input_ids"]
    same = 0
    for r in train:
        if r["label"] == "no_call":
            assert n2[r["sample_id"]] == r["prompt"] + r["cands"][0], r["sample_id"]
            same += 1
    dev = [json.loads(l) for l in open(N9 / "dev.jsonl")]
    val = [row(e) for e in random.Random(92002).sample(dev, 128)]
    budget = {}
    for name, rs in (("n9_train", train), ("n9_val", val)):
        p = N9 / f"{name}.inputs.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        sft = [len(r["prompt"]) + len(r["cands"][r["gold_c"]]) for r in rs]
        negs = [len(r["prompt"]) + len(r["cands"][r["gold_c"]]) + sum(len(r["cands"][j]) for j in r["neg_c"]) for r in rs]
        allc = [len(r["prompt"]) + sum(map(len, r["cands"])) for r in rs]
        assert max(sft) <= MAXLEN and max(allc) <= MAXLEN + 1024, (max(sft), max(allc))
        byk = collections.defaultdict(list)
        for r, a in zip(rs, allc):
            byk[r["k"]].append(a)
        man["files"][p.name] = {"rows": len(rs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                "tokens_pack_gold": sum(sft), "tokens_pack_negs": sum(negs), "tokens_pack_all": sum(allc),
                                "max_pack_gold": max(sft), "max_pack_negs": max(negs), "max_pack_all": max(allc),
                                "mean_cand_tokens": round(sum(len(c) for r in rs if r["label"] == "tool" for c in r["cands"]) /
                                                          max(1, sum(len(r["cands"]) for r in rs if r["label"] == "tool")), 2),
                                "max_pack_all_by_k": {k: max(v) for k, v in sorted(byk.items())}}
        budget[name] = man["files"][p.name]
    man["nocall_rows_token_identical_to_n2"] = same
    t = budget["n9_train"]
    man["relative_forward_tokens"] = {"gold (E1, E1w)": 1.0, "negs (E2)": round(t["tokens_pack_negs"] / t["tokens_pack_gold"], 3),
                                      "all (E3)": round(t["tokens_pack_all"] / t["tokens_pack_gold"], 3)}
    (ROOT / "data/manifests/derived/pt_n9_inputs.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
