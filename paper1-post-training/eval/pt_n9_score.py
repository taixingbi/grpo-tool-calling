"""Paper 1 / N9-F (D-092): unconstrained teacher-forced candidate scores (pairwise discrimination). PREPARED, NOT RUN.

  python pt_n9_score.py --items data/processed/pt/n9/diag.jsonl --adapter ckpt/pt/n9/e2/trainer/checkpoint-186 --tag e2 \
      --out-dir results/pt_runs/n9/score [--k 50,100] [--density low,high] [--base <merged dir>]
For every item: s_c = sum log p("<name><|im_end|>" | prompt) for every candidate, from ONE packed forward
(pt_n9_losses; verified equal to K separate forwards in tests/test_pt_n9.py). Never vLLM post-constraint log-probs.
Per item it writes: the score of every candidate, score-argmax correctness, pairwise wins of the gold over each
near-duplicate distractor (n9.relations), the margin to the best near-duplicate and to the best distractor.
diag outputs go to <out-dir>/sealed/ with their sha256 in SEALED_SCORES.json (PT_N9_DIAG_COLLECT=1 required, as pt_eval).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/train"))
from routing import conditions as C  # noqa: E402
from pt_n9_losses import candidate_scores, collate_packed, token_logprobs  # noqa: E402

MODEL, REV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def score_items(model, tok, items, device):
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = []
    for ex in items:
        inv = {v: k for k, v in C.identifiers(ex, "R_name").items()}
        tids = [c["tool_id"] for c in ex["candidates"]]
        prompt = tok(C.render(tok, ex, "R_name"), add_special_tokens=False)["input_ids"]
        cands = [tok(inv[t], add_special_tokens=False)["input_ids"] + [eot] for t in tids]
        b = collate_packed([{"prompt": prompt, "cands": cands}], tok.pad_token_id, base.dtype)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.no_grad():
            h = base.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], position_ids=b["position_ids"], use_cache=False).last_hidden_state
            lp = token_logprobs(h, base.lm_head, b["tok_b"], b["tok_q"], b["tok_y"], checkpoint=False)
            s = candidate_scores(lp, b["tok_c"], b["n_cands"]).float().cpu().tolist()
        gi = tids.index(ex["gold"][0])
        nd = [tids.index(t) for t in (ex.get("n9") or {}).get("relations", {})]
        others = [j for j in range(len(tids)) if j != gi]
        out.append({"id": ex["id"], "split": ex["split"], "k": ex["k"], "density": (ex.get("n9") or {}).get("density"),
                    "scores": [round(x, 5) for x in s], "gold_c": gi, "argmax_correct": int(max(range(len(s)), key=s.__getitem__) == gi),
                    "nd_wins": [int(s[gi] > s[j]) for j in nd], "margin_best_nd": round(s[gi] - max(s[j] for j in nd), 5) if nd else None,
                    "margin_best_distractor": round(s[gi] - max(s[j] for j in others), 5)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base", default=None, help="merged base directory (default: the pinned base model)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", default=None)
    ap.add_argument("--density", default=None)
    a = ap.parse_args()
    diag = "/pt/n9/diag" in str(Path(a.items).resolve())
    if diag and os.environ.get("PT_N9_DIAG_COLLECT") != "1":
        raise SystemExit("refusing to score the sealed N9 diag split outside the approved window (PT_N9_DIAG_COLLECT=1)")
    if "/pt/n8/" in str(Path(a.items).resolve()):
        raise SystemExit("refusing: N2-confirm2 is sealed")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src = {"pretrained_model_name_or_path": a.base} if a.base else {"pretrained_model_name_or_path": MODEL, "revision": REV}
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    m = AutoModelForCausalLM.from_pretrained(**src, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32, attn_implementation="sdpa").to(dev)
    if a.adapter:
        m = PeftModel.from_pretrained(m, a.adapter)
    m.eval()
    items = [json.loads(l) for l in open(a.items)]
    if a.k:
        items = [e for e in items if e["k"] in {int(x) for x in a.k.split(",")}]
    if a.density:
        items = [e for e in items if (e.get("n9") or {}).get("density") in set(a.density.split(","))]
    t0 = time.time()
    rows = score_items(m, tok, items, dev)
    out = Path(a.out_dir) / ("sealed" if diag else "")
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"score.{a.tag}.{Path(a.items).stem}.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if diag:
        sp = out / "SEALED_SCORES.json"
        reg = json.loads(sp.read_text()) if sp.exists() else {}
        reg[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rows), "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        sp.write_text(json.dumps(reg, indent=1) + "\n")
    print(json.dumps({"tag": a.tag, "n": len(rows), "wall_s": round(time.time() - t0, 1),
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None}))


if __name__ == "__main__":
    main()
