"""Paper 1 / P1-E: protocol freeze (D-070). Applies the pre-declared selection rules to the DEV analysis and writes
results/P1E_protocol_freeze.json (hashes of data, sealed outputs and analysis code; dev-fitted parameters; selected
methods; gates). After this file exists, p1e_analyze.py --split confirm may read the sealed outputs, once.

  python paper1-tool-routing/scripts/p1e_freeze.py
Then:  python paper1-tool-routing/scripts/p1e_gates.py   (evaluates the frozen gates on confirm)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/paper1_runs/p1e"
OUT = ROOT / "results/P1E_protocol_freeze.json"

BASE_E1 = "1.5b:N_name:greedy"        # primary baseline: the stronger original 1.5B interface on dev
BASE_E1_SECONDARY = "1.5b:R_id:greedy"
BASE_E3 = "R_id:greedy"               # the configuration with the reported position swing (P1-D)
GATES = {
    "G1_nocall_calibration": {
        "method": "selected E1 method", "baseline": BASE_E1, "set": "P1-E confirm core composite",
        "criteria": {"a_call_on_nocall_rate_reduction_pp": ">= 15 (point) and paired CI of NO_CALL accuracy difference > 0",
                     "b_joint_accuracy_gain_pp": ">= 3 (point) and paired CI lower bound > 0",
                     "c_tool_call_recall_drop_pp": "<= 3 (point)",
                     "d_correct_tool_accuracy_drop_pp": "<= 3 (point)"}},
    "G2_position": {
        "method": "selected E3 method", "baseline": BASE_E3, "set": "P1-E confirm rotation items (10 rotations per request)",
        "criteria": {"a_first_last_gap_reduction": ">= 50% (point) and paired CI of the gap difference excludes 0",
                     "b_average_tool_accuracy": "non-inferior: paired CI lower bound of (method - baseline) > -2 pp",
                     "c_cost": "report prompts per request and tokens (no threshold)"}},
    "G3_hybrid": {
        "method": "H_acc (selected on dev)", "baseline": "frozen Qwen2.5-7B, routing prompt, greedy, same candidate sets",
        "set": "P1-E confirm core composite (+ cross-domain confirm for e)",
        "criteria": {"a_noninferiority": "paired CI lower bound of (hybrid - 7B) joint accuracy > -2 pp",
                     "b_7b_invocation_rate": "<= 50% of requests",
                     "c_cost": "illustrative cost per 1,000 requests below the 7B alone",
                     "d_no_call_accuracy": ">= 7B NO_CALL accuracy - 5 pp (point)",
                     "e_cross_domain": ">= 7B cross-domain joint accuracy - 5 pp (point)"}}}
STATS = ("paired cluster bootstrap, 4,000 resamples, 95% percentile CI (clusters: source pool row; rotation items: base "
         "request); exact McNemar as a secondary test; Wilson CIs for single proportions; the three gates are separate "
         "pre-specified hypotheses (no multiplicity adjustment); non-inferiority judged by the CI lower bound against the margin")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select_e1(M):
    b = M[BASE_E1]["core"]
    cands = []
    for m, d in M.items():
        if not (m.startswith("1.5b:") or m.startswith("2stage:")) or "core" not in d:
            continue
        c = d["core"]
        if c["tool_call_recall"] >= b["tool_call_recall"] - 0.02 and c["correct_tool_accuracy"] >= b["correct_tool_accuracy"] - 0.02:
            n_req = 1 if m.endswith(":greedy") else 2
            cands.append((c["joint_accuracy"], -n_req, m))
    return max(cands)[2] if cands else None


def select_e3(E3):
    base = E3[BASE_E3]
    cands = []
    for k, v in E3.items():
        if k.startswith("7b:"):
            continue                      # descriptive reference, not a 1.5B mitigation
        opts = [(k, v, 1)] + [(f"{k}:vote{m}", v[f"vote{m}"], m) for m in (5, 10) if f"vote{m}" in v]
        for name, d, prompts in opts:
            if prompts > 5:
                continue
            gap = d["first_minus_last"]
            ok = gap <= 0.4 * base["first_minus_last"] and d["tool_avg"] >= base["tool_avg"] - 0.01 and d["all_avg_joint"] >= base["all_avg_joint"] - 0.01
            if ok:
                cands.append((d["all_avg_joint"], -prompts, name))
    best = max(cands)[2] if cands else None
    single = max([c for c in cands if c[1] == -1], default=(None, None, None))[2]
    return best, single


def main() -> int:
    if OUT.exists():
        raise SystemExit("freeze already exists; it is never rewritten")
    A = json.loads((RUNS / "analysis_dev.json").read_text())
    e1 = select_e1(A["E1"]["methods"])
    e3, e3_single = select_e3(A["E3"])
    seals = {}
    for d in ("w1", "shared7b", "cpu"):
        p = RUNS / d / "sealed/SEALED.json"
        seals[d] = json.loads(p.read_text()) if p.exists() else {}
    code = {p: sha(ROOT / p) for p in ("paper1-tool-routing/scripts/p1e_analyze.py", "paper1-tool-routing/routing/evalx.py",
                                        "paper1-tool-routing/routing/conditions.py", "paper1-tool-routing/scripts/p1e_freeze.py",
                                        "paper1-tool-routing/scripts/p1e_gates.py")}
    man = json.loads((ROOT / "data/manifests/derived/paper1e_bench.json").read_text())
    F = {"decision": "D-070", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "data": {k: v["sha256"] for k, v in man["files"].items()} | {f"xdomain_{k}": v["sha256"] for k, v in man["xdomain"]["files"].items()},
         "sealed_outputs": seals, "analysis_code_sha256": code, "analysis_dev_sha256": sha(RUNS / "analysis_dev.json"),
         "params_dev_fit": A["params_dev_fit"], "hybrid_selected": A["E4"]["core"].get("selected"),
         "selected": {"E1": e1, "E1_baseline": BASE_E1, "E1_secondary_baseline": BASE_E1_SECONDARY, "E3": e3,
                      "E3_single_prompt": e3_single, "E3_baseline": BASE_E3, "E4": "H_acc", "E4_secondary": ["H_cost", "H_no7b"]},
         "selection_rules": {
             "E1": f"max dev core joint accuracy among single-model 1.5B methods (prefix 1.5b: or 2stage:) with dev tool-call recall and "
                   f"correct-tool accuracy each >= {BASE_E1} - 2 pp; tie -> fewer requests",
             "E3": f"max dev rotation joint accuracy (tool + NO_CALL items, mean over 10 rotations) with <= 5 prompts per request, dev "
                   f"first-last gap <= 40% of {BASE_E3}'s, and dev average tool accuracy and joint accuracy >= {BASE_E3} - 1 pp; tie -> fewer prompts",
             "E4": "H_acc: max dev joint accuracy among gated configurations with dev 7B invocation <= 50% (tie -> lower cost); "
                   "H_cost: cheapest configuration within 1 pp of the dev 7B; H_no7b: best BM25-gate -> 1.5B configuration"},
         "gates": GATES, "statistics": STATS,
         "notes": ["confirm outputs were collected before this freeze and sealed by sha256 at collection; none had been read",
                   "lexically-hard stratum (core tool items whose gold is not BM25's top-1, plus NO_CALL items whose top BM25 score passes "
                   "the dev BM25 threshold) is reported for LLM-vs-LLM comparisons only",
                   "cross-domain items have no retrieval-subset outputs: a selected hybrid escalates on the full 10-tool set there"]}
    OUT.write_text(json.dumps(F, indent=1) + "\n")
    print(json.dumps(F["selected"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
