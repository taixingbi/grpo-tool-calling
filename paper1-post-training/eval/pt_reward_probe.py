"""Paper 1 / PT-R6 (D-078): GRPO reward-signal probe of a served checkpoint (no training, no test / confirm data).

  python paper1-post-training/eval/pt_reward_probe.py --model sftsel --pool data/processed/pt/grpo_R_name.jsonl \
      --out results/pt_runs/r1/probe.sftsel.pool.jsonl
  python paper1-post-training/eval/pt_reward_probe.py --model base --items data/processed/pt/dev.jsonl --out ...
For every prompt, n = 8 samples at temperature 1 / top_p 1 / no top_k (the GRPO rollout distribution, max 32 tokens) are
scored with the unchanged GRPO reward (1 = correct decision, else 0). Writes one row per prompt {id, track, subtype, label,
k, successes, n, outcomes} (gitignored); the group's reward variance is p(1-p) with p = successes / n. This reproduces
the rollout groups GRPO would see from that checkpoint; it uses training prompts or dev items only.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import outcome  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", help="GRPO pool (rendered prompts)")
    ap.add_argument("--items", help="dev items (rendered here with --tokenizer)")
    ap.add_argument("--tokenizer", default=str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    if a.pool:
        exs = [json.loads(l) for l in open(a.pool)]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        exs = [dict(e, cond="R_name", prompt=C.render(tok, e, "R_name")) for e in map(json.loads, open(a.items))]
        assert all(e["split"] == "dev" for e in exs), "probe is restricted to training prompts and dev items"
    url = a.endpoint.rstrip("/") + "/v1/completions"

    def one(ex):
        body = {"model": a.model, "prompt": ex["prompt"], "max_tokens": 32, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "n": a.n, "seed": 7}
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
            out = json.loads(r.read())
        oc = [outcome(C.parse_greedy(c["text"], ex, ex["cond"]), ex) for c in out["choices"]]
        succ = sum(o in ("correct_tool", "correct_no_call") for o in oc)
        return {"id": ex["id"], "track": ex["track"], "subtype": ex.get("subtype"), "label": ex["label"], "k": len(ex["candidates"]),
                "successes": succ, "n": len(oc), "outcomes": dict(collections.Counter(oc))}
    with cf.ThreadPoolExecutor(48) as p:
        rows = list(p.map(one, exs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    st = {"model": a.model, "prompts": n, "all_correct": sum(r["successes"] == r["n"] for r in rows) / n,
          "all_wrong": sum(r["successes"] == 0 for r in rows) / n, "mean_success": sum(r["successes"] / r["n"] for r in rows) / n}
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
