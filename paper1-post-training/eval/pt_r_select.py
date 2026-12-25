"""Paper 1 / PT-R (D-078): dev-only checkpoint selection for the replication runs; the rule of pt_select.py (D-073)
unchanged: highest dev joint accuracy over all dev items (greedy, R_name); ties -> the earliest checkpoint in the order given.

  python paper1-post-training/eval/pt_r_select.py --dir results/pt_runs/r1 --tag sftR_dev --stage sft_s43 \
      --models s43_125,s43_250,s43_375,s43_500
Writes <dir>/sel_<stage>.txt and appends to <dir>/selections.json. Optional --node FILE also writes the selection to
~/grpo-tool-calling/window/FILE on gpu-node-1 (for a later node job).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def joint(p):
    rows = [json.loads(l) for l in open(p)]
    return sum(r["outcome"] in ("correct_tool", "correct_no_call") for r in rows) / len(rows), len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--cond", default="R_name")
    ap.add_argument("--node", default=None)
    ap.add_argument("--value", default=None, help="python format applied to the selection for --node, e.g. '{m}'")
    a = ap.parse_args()
    d = Path(a.dir)
    ms = [m for m in a.models.split(",") if (d / f"{a.tag}.{m}.{a.cond}.dev.jsonl").exists()]
    if not ms:
        raise SystemExit(f"no dev files for {a.models}")
    sc = {m: joint(d / f"{a.tag}.{m}.{a.cond}.dev.jsonl") for m in ms}
    best = max(v[0] for v in sc.values())
    sel = next(m for m in ms if sc[m][0] == best)
    (d / f"sel_{a.stage}.txt").write_text(sel + "\n")
    rec = {"stage": a.stage, "selected": sel, "dev_joint": {k: round(v[0], 4) for k, v in sc.items()}, "n_dev": sc[sel][1],
           "candidates": a.models.split(","), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sp = d / "selections.json"
    allr = json.loads(sp.read_text()) if sp.exists() else []
    allr.append(rec)
    sp.write_text(json.dumps(allr, indent=1) + "\n")
    print(json.dumps(rec), flush=True)
    if a.node:
        subprocess.run(["ssh", "-o", "ConnectTimeout=15", "gpu-node-1", f"echo {sel} > ~/grpo-tool-calling/window/{a.node}"],
                       check=True, stdin=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
