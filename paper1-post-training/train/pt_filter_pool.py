"""Paper 1 / PT-E (window 2, D-075): offline difficulty filtering of the GRPO prompt pool with the starting policy.

  python paper1-post-training/train/pt_filter_pool.py --pool data/processed/pt/grpo_R_name.jsonl --model srvS \
      --out data/processed/pt/grpo_R_name_D2.jsonl [--endpoint http://127.0.0.1:18100]
For every TRAINING prompt, draw n = 8 samples at temperature 1 (the GRPO sampling distribution) from the served starting
checkpoint and score them with the unchanged GRPO reward (1 = correct decision). Keep prompts whose empirical success rate
is strictly between 0 and 1, i.e. groups that would carry a non-zero GRPO advantage. Only training prompts are used; no
dev or test item is touched. Writes the filtered pool and <out>.stats.json, and copies the pool to the node.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import outcome  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    pool = [json.loads(l) for l in open(a.pool)]
    url = a.endpoint.rstrip("/") + "/v1/completions"

    def one(ex):
        body = {"model": a.model, "prompt": ex["prompt"], "max_tokens": 32, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "n": a.n, "seed": 7}
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
            out = json.loads(r.read())
        ok = [outcome(C.parse_greedy(c["text"], ex, ex["cond"]), ex) in ("correct_tool", "correct_no_call") for c in out["choices"]]
        return sum(ok) / len(ok)
    with cf.ThreadPoolExecutor(48) as p:
        acc = list(p.map(one, pool))
    keep = [ex for ex, s in zip(pool, acc) if 0 < s < 1]
    with open(a.out, "w") as f:
        for ex in keep:
            f.write(json.dumps(ex) + "\n")
    st = {"pool": len(pool), "kept": len(keep), "all_correct": sum(s == 1 for s in acc), "all_wrong": sum(s == 0 for s in acc),
          "mean_success": round(sum(acc) / len(acc), 4), "kept_by_label": {l: sum(e["label"] == l for e in keep) for l in ("tool", "no_call")},
          "kept_by_track": {t: sum(e["track"] == t for e in keep) for t in sorted({e["track"] for e in pool})}}
    Path(a.out + ".stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st), flush=True)
    subprocess.run(["scp", "-q", a.out, f"gpu-node-1:grpo-tool-calling/{a.out}"], check=True, stdin=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
