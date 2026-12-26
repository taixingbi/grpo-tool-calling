"""Paper 1 / N4-G (D-088): POST-HOC, exploratory (run after the freeze; not registered). Separates call-threshold effects from
selection effects: on N2 eval tool items where both the S-HN start and a GRPO arm call a tool, the paired accuracy change
(request-clustered bootstrap); the outcomes of start-missed calls that GRPO now makes; selection accuracy given a call.
  python paper1-post-training/eval/pt_n4g_posthoc.py   # -> results/PT_N4G_posthoc_threshold.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from pt_n4g_analyze import cboot  # noqa: E402

CALL = ("correct_tool", "wrong_tool")


def main() -> int:
    ev = {e["id"]: e for e in map(json.loads, open(ROOT / "data/processed/pt/n2/eval.jsonl"))}
    sel = {r["stage"]: r["selected"] for r in json.loads((ROOT / "results/PT_N4G_freeze.json").read_text())["selections"]}
    ld = lambda m: {r["id"]: r for r in map(json.loads, open(ROOT / f"results/pt_runs/n4g/sealed/final_eval.{m}.R_name.eval.jsonl"))}  # noqa: E731
    S = ld("n4grpo")
    ids = [i for i in sorted(ev) if ev[i]["label"] == "tool"]
    o = lambda M, i: X.outcome_x(M[i]["pred"], ev[i])  # noqa: E731
    out = {"status": "post-hoc exploratory (D-088)"}
    for arm, st in (("G-uni", "n4_uni"), ("G-dyn", "n4_dyn"), ("G-anchor", "n4_anchor")):
        R = ld(sel[st])
        both = [i for i in ids if o(S, i) in CALL and o(R, i) in CALL]
        d = np.array([int(o(R, i) == "correct_tool") - int(o(S, i) == "correct_tool") for i in both])
        dm, ci = cboot(d, [ev[i]["provenance"]["pid"] for i in both])
        conv = [o(R, i) for i in ids if o(S, i) == "missed_call" and o(R, i) in CALL]
        acc = lambda M: round(sum(o(M, i) == "correct_tool" for i in ids) / max(1, sum(o(M, i) in CALL for i in ids)), 4)  # noqa: E731
        out[arm] = {"selection_acc_when_both_call": {"n": len(both), "delta": dm, "ci95": ci},
                    "start_missed_now_called": {"n": len(conv), "correct": conv.count("correct_tool"), "wrong": conv.count("wrong_tool")},
                    "conditional_selection_acc": {"start": acc(S), "grpo": acc(R)}}
    (ROOT / "results/PT_N4G_posthoc_threshold.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
