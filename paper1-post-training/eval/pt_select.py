"""Paper 1 / PT: pre-registered dev-only selections (D-073), run inside the GPU window by the workstation jobs.

  python paper1-post-training/eval/pt_select.py --stage rep   --dir results/pt_runs/w1
  python paper1-post-training/eval/pt_select.py --stage sft   --dir results/pt_runs/w1 --models sft125,sft250,sft375,sft500
  python paper1-post-training/eval/pt_select.py --stage grpoC --dir results/pt_runs/w1 --models gC050,gC100,gC150
Rules (dev split, all 837 items, greedy decoding):
  rep    representation with the higher frozen-base dev joint accuracy among R_id (opaque Tool IDs) and R_name (tool names);
         tie -> R_id
  sft / grpoC / grpoD   checkpoint with the highest dev joint accuracy; tie -> the earliest checkpoint (less training)
Writes <dir>/sel_<stage>.txt, appends to <dir>/selections.json and copies the selection to the node (window/pt_<stage>.txt)
so that the next node job can read it.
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
    ap.add_argument("--stage", required=True, choices=["rep", "sft", "grpoC", "grpoD", "grpoCx", "grpoD2"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--no-node", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    if a.stage == "rep":
        sc = {rep: joint(d / f"base_dev.base.{rep}.dev.jsonl") for rep in ("R_id", "R_name")}
        sel = "R_name" if sc["R_name"][0] > sc["R_id"][0] else "R_id"
    else:
        rep = (d / "sel_rep.txt").read_text().strip()
        ms = [m for m in a.models.split(",") if (d / f"{a.stage}_dev.{m}.{rep}.dev.jsonl").exists()]
        sc = {m: joint(d / f"{a.stage}_dev.{m}.{rep}.dev.jsonl") for m in ms}
        best = max(v[0] for v in sc.values())
        sel = next(m for m in ms if sc[m][0] == best)          # earliest checkpoint among ties
    (d / f"sel_{a.stage}.txt").write_text(sel + "\n")
    rec = {"stage": a.stage, "selected": sel, "dev_joint": {k: round(v[0], 4) for k, v in sc.items()},
           "n_dev": next(iter(sc.values()))[1], "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sp = d / "selections.json"
    allr = json.loads(sp.read_text()) if sp.exists() else []
    allr.append(rec)
    sp.write_text(json.dumps(allr, indent=1) + "\n")
    print(json.dumps(rec), flush=True)
    if not a.no_node:
        val = sel
        if a.stage == "sft":
            val = sel.replace("sft", "")                       # checkpoint step for the merge job
        subprocess.run(["ssh", "-o", "ConnectTimeout=15", "gpu-node-1", f"echo {val} > ~/grpo-tool-calling/window/pt_{a.stage}.txt"],
                       check=True, stdin=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
