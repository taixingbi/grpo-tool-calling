"""Paper 1 / N9-E (D-092): in-window check that packed candidate scores equal K separate forwards on the REAL model.

  .venv-gpu/bin/python paper1-post-training/eval/pt_n9_pack_check.py [--n 3]
Takes the n longest N9-dev items (K = 100), scores every candidate with one packed forward and with separate
forwards (prompt + candidate), bf16. Fails (exit 1, the window stops before any training) if the maximum absolute
difference exceeds 0.05 nats or the argmax differs. Writes runs/pt_n9_pack_check.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import conditions as C  # noqa: E402
from pt_n9_score import MODEL, REV, score_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    items = sorted((json.loads(l) for l in open(ROOT / "data/processed/pt/n9/dev.jsonl")), key=lambda e: -e["k"])[: a.n]
    packed = score_items(m, tok, items, "cuda")
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    worst, agree = 0.0, True
    for ex, pr in zip(items, packed):
        inv = {v: k for k, v in C.identifiers(ex, "R_name").items()}
        p = tok(C.render(tok, ex, "R_name"), add_special_tokens=False)["input_ids"]
        ref = []
        for c in ex["candidates"]:
            y = tok(inv[c["tool_id"]], add_special_tokens=False)["input_ids"] + [eot]
            with torch.no_grad():
                lp = torch.log_softmax(m(input_ids=torch.tensor([p + y], device="cuda")).logits[0].float(), -1)
            ref.append(sum(float(lp[len(p) - 1 + i, t]) for i, t in enumerate(y)))
        worst = max(worst, max(abs(x - y) for x, y in zip(pr["scores"], ref)))
        agree &= max(range(len(ref)), key=ref.__getitem__) == max(range(len(ref)), key=pr["scores"].__getitem__)
    res = {"items": len(items), "k": [e["k"] for e in items], "max_abs_diff_nats": round(worst, 5), "argmax_agree": agree,
           "ok": worst <= 0.05 and agree}
    Path(ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs/pt_n9_pack_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
