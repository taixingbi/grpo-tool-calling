"""Paper 1 / N8-A (D-090): power of N2-confirm2 with the REQUEST as the sampling unit (CPU; uses stored N2 eval outputs
only to estimate request-level variances; nothing on confirm2 is evaluated).

  python paper1-post-training/data/pt_n8_power.py   # -> results/PT_N8_power.json
For a paired comparison A - B, each request contributes d_r = mean over its 5 candidate-set sizes of
(correct_A - correct_B). Var(mean d) = w_t^2 s_t^2 / n_t + w_n^2 s_n^2 / n_n for a set with n_t tool and n_n NO_CALL
requests weighted w_t / w_n (confirm2: 1/2 each). MDE (two-sided alpha 0.05, power 0.8) = 2.80 * SE.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import evalx as X  # noqa: E402

N2 = ROOT / "data/processed/pt/n2"


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def main() -> int:
    ev = {e["id"]: e for e in map(json.loads, open(N2 / "eval.jsonl"))}
    D4, D4G = ROOT / "results/pt_runs/n4/sealed", ROOT / "results/pt_runs/n4g/sealed"
    R = {"S-conv": load(D4 / "final_eval.sftconv.R_name.eval.jsonl"), "S-HN": load(D4 / "final_eval.hn248.R_name.eval.jsonl"),
         "S-ctrl": load(D4 / "final_eval.ctrl248.R_name.eval.jsonl"), "start": load(D4G / "final_eval.n4grpo.R_name.eval.jsonl"),
         "G-uni": load(D4G / "final_eval.uni025.R_name.eval.jsonl")}
    man = json.load(open(ROOT / "data/manifests/derived/pt_n8.json"))
    n_t = sum(v for k, v in man["achieved_requests"].items() if k != "nocall")
    n_n = man["achieved_requests"]["nocall"]
    out = {"decision": "D-090", "confirm2_requests": {"tool": n_t, "no_call": n_n}, "pairs": {}}
    for a, b in (("S-HN", "S-conv"), ("S-HN", "S-ctrl"), ("G-uni", "start"), ("S-conv", "S-ctrl")):
        per = {}
        for i, e in ev.items():
            d = int(X.correct(X.outcome_x(R[a][i]["pred"], e))) - int(X.correct(X.outcome_x(R[b][i]["pred"], e)))
            per.setdefault((e["provenance"]["pid"], e["label"]), []).append(d)
        s = {lab: float(np.std([np.mean(v) for (p, l), v in per.items() if l == lab], ddof=1)) for lab in ("tool", "no_call")}
        se_bal = np.sqrt(0.25 * s["tool"] ** 2 / n_t + 0.25 * s["no_call"] ** 2 / n_n)
        se_tool = s["tool"] / np.sqrt(n_t)
        se_nc = s["no_call"] / np.sqrt(n_n)
        need = {f"{m}pp": int(np.ceil((2.80 / (m / 100)) ** 2 * (0.25 * s["tool"] ** 2 + 0.25 * s["no_call"] ** 2) * 2)) for m in (2, 3, 5)}
        out["pairs"][f"{a} - {b}"] = {"request_sd": {k: round(v, 4) for k, v in s.items()},
                                      "mde_balanced_joint_pp": round(2.80 * se_bal * 100, 2), "mde_tool_items_pp": round(2.80 * se_tool * 100, 2),
                                      "mde_nocall_items_pp": round(2.80 * se_nc * 100, 2),
                                      "requests_needed_balanced_for_mde": need}
    out["note"] = ("request-level SDs from the inspected N2 eval (75/25 tool/NO_CALL; confirm2 is 50/50). requests_needed assumes "
                   "equal tool and NO_CALL request counts (total shown).")
    (ROOT / "results/PT_N8_power.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
