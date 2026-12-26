"""Paper 1 / N7-B (D-090): registered matched-call-rate and decoupled-router analysis (CPU).

  python paper1-post-training/eval/pt_n7b_analyze.py --select   # DEV ONLY: thresholds, combinations -> results/PT_N7B_freeze.json
  python paper1-post-training/eval/pt_n7b_analyze.py            # eval analysis (refuses without the freeze) -> results/PT_N7B_analysis.json
Inputs: stored greedy outputs with first-token scores (results/pt_runs/n4*/), N7-B forced-choice outputs (results/pt_runs/n7b/
t1.*: decoding constrained to the candidate names, so NO_CALL is impossible). Scores: S1 = log p_call - log p_nc (first token).
S2 / S3 (sequence-level) are NOT used: the registered log-prob check found constraint-processed log-probs (single-choice
log-prob ~ 0), which the protocol (PT_N7B section 3) declares invalid for sequence scores.
Router family R(det, cho, tau): call iff S1_det >= tau; tool = forced choice of `cho`. A calibrated single model is R(m, m, tau).
Registered criteria (PT_N7B section 6, unchanged):
  R1  S-HN at S-conv's dev-matched call rate (upward): correct-tool delta vs greedy S-conv within +-1.5 pp and NO_CALL >= S-conv
  R2  forced-choice accuracy S-HN - S-conv and G-uni - start: paired CI excluding 0
  R3  best detector (dev AUROC) + best chooser (dev forced accuracy) at its dev-optimal tau vs the best single model at its
      dev-optimal tau: joint delta >= +2 pp with CI > 0 on eval
  R4  per-K forced-choice accuracy and call AUROC (descriptive)
CIs: request-clustered bootstrap (2,000). Threshold uncertainty: joint bootstrap that resamples dev requests (refit tau) and eval
requests together (1,000 draws) for the R1 / R3 comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from pt_n7a_diagnostics import wauc  # noqa: E402

N2 = ROOT / "data/processed/pt/n2"
D4, D4G, D7 = ROOT / "results/pt_runs/n4", ROOT / "results/pt_runs/n4g", ROOT / "results/pt_runs/n7b"
FREEZE = ROOT / "results/PT_N7B_freeze.json"
NC = "NO_CALL"
# name -> (greedy dev file, greedy eval file, forced tag)
M = {"Base": (D4 / "n2dev.n3sft", D4 / "sealed/final_eval.n3sft", "n7sft"), "S-conv": (D4 / "n2dev.sftconv", D4 / "sealed/final_eval.sftconv", "sftconv"),
     "S-ctrl": (D4 / "n2dev.ctrl248", D4 / "sealed/final_eval.ctrl248", "ctrl248"), "S-HN": (D4 / "n2dev.hn248", D4 / "sealed/final_eval.hn248", "hn248"),
     "S-HN-cur": (D4 / "n2dev.cur186", D4 / "sealed/final_eval.cur186", "cur186"), "S-HN start": (D4G / "n2dev.n4grpo", D4G / "sealed/final_eval.n4grpo", "n7grpo"),
     "G-uni": (D4G / "n2dev.uni025", D4G / "sealed/final_eval.uni025", "uni025"), "G-dyn": (D4G / "n2dev.dyn050", D4G / "sealed/final_eval.dyn050", "dyn050"),
     "G-anchor": (D4G / "n2dev.anc025", D4G / "sealed/final_eval.anc025", "anc025")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def s1(r):
    return float(np.log(max(r["p_call"], 1e-12)) - np.log(max(r["p_nc"], 1e-12)))


class Data:
    """per split: item arrays aligned to sorted ids"""

    def __init__(self, split):
        it = {e["id"]: e for e in map(json.loads, open(N2 / f"{split}.jsonl"))}
        self.ids = sorted(it)
        self.it = it
        self.y = np.array([it[i]["label"] == "tool" for i in self.ids])
        self.k = np.array([it[i]["k"] for i in self.ids])
        self.track = np.array([it[i]["track"] for i in self.ids])
        self.flag = np.array([it[i]["provenance"]["flag_ambiguous"] for i in self.ids])
        pid = [it[i]["provenance"]["pid"] for i in self.ids]
        keys = {}
        self.cl = np.array([keys.setdefault(p, len(keys)) for p in pid])
        self.G = len(keys)
        self.S, self.greedy_ok, self.forced_ok, self.forced_invalid, self.greedy_called = {}, {}, {}, {}, {}
        sfx = "dev" if split == "dev" else "eval"
        for m, (gdev, geval, tag) in M.items():
            g = load(f"{gdev if split == 'dev' else geval}.R_name.{sfx}.jsonl")
            fp = (D7 if split == "dev" else D7 / "sealed") / f"t1.{tag}.R_name.{sfx}.jsonl"
            f = load(fp) if fp.exists() else {}
            self.S[m] = np.array([s1(g[i]) for i in self.ids])
            go = [X.outcome_x(g[i]["pred"], it[i]) for i in self.ids]
            self.greedy_ok[m] = np.array([X.correct(o) for o in go])
            self.greedy_called[m] = np.array([g[i]["pred"] not in (NC, "INVALID") for i in self.ids])
            # forced choice on tool items: correct iff the constrained choice is a gold; INVALID counts as wrong (reported)
            self.forced_ok[m] = np.array([bool(i in f and f[i]["forced"] in it[i]["gold"]) if it[i]["label"] == "tool" else False for i in self.ids])
            self.forced_invalid[m] = sum(1 for i in self.ids if i in f and f[i]["forced"] == "INVALID")
            if it[self.ids[0]] and f:
                assert all(i in f for i in self.ids if it[i]["label"] == "tool"), (m, split, "forced outputs missing")
        self.has_forced = {m: (D7 / ("" if split == "dev" else "sealed") / f"t1.{M[m][2]}.R_name.{sfx}.jsonl").exists() for m in M}

    def router(self, det, cho, tau):
        """per-item correctness of R(det, cho, tau)"""
        call = self.S[det] >= tau
        return np.where(self.y, call & self.forced_ok[cho], ~call), call


def fit_tau_rate(S, rate):
    """tau whose call rate (S >= tau) is closest to `rate`"""
    s = np.sort(S)[::-1]
    n = int(round(rate * len(s)))
    if n <= 0:
        return float(s[0] + 1)
    if n >= len(s):
        return float(s[-1] - 1)
    return float((s[n - 1] + s[n]) / 2)


def fit_tau_opt(D, det, cho, idx=None):
    """tau maximising joint accuracy of R(det, cho, tau) on (a subset of) the data"""
    idx = np.arange(len(D.ids)) if idx is None else idx
    S = D.S[det][idx]
    y = D.y[idx]
    fo = D.forced_ok[cho][idx]
    o = np.argsort(-S)
    S_, y_, fo_ = S[o], y[o], fo[o]
    # calling the top-j items: correct = sum(fo over called tool) + (#nocall not called)
    gain = np.cumsum(np.where(y_, fo_.astype(float), -1.0))   # relative to "call nothing" (all NO_CALL correct)
    j = int(np.argmax(np.concatenate([[0.0], gain])))
    if j == 0:
        return float(S_[0] + 1)
    if j >= len(S_):
        return float(S_[-1] - 1)
    return float((S_[j - 1] + S_[j]) / 2)


def cboot(v, cl, G, B=2000, seed=0):
    s, n = np.bincount(cl, weights=v, minlength=G), np.bincount(cl, minlength=G).astype(float)
    dr = np.random.default_rng(seed).integers(0, G, size=(B, G))
    m = s[dr].sum(1) / n[dr].sum(1)
    return round(float(v.mean()), 4), [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def auc_ci(D, m, idx, B=1000):
    y = D.y[idx].astype(int)
    S = D.S[m][idx]
    cl = D.cl[idx]
    keys = {c: j for j, c in enumerate(np.unique(cl))}
    c2 = np.array([keys[c] for c in cl])
    G = len(keys)
    pt = wauc(S, y, np.ones(len(S)))
    dr = np.random.default_rng(0).integers(0, G, size=(B, G))
    bs = [wauc(S, y, np.bincount(d, minlength=G)[c2].astype(float)) for d in dr]
    return round(pt, 4), [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]


def auprc(S, y):
    o = np.argsort(-S)
    yy = y[o].astype(float)
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return round(float((prec * yy).sum() / max(1, yy.sum())), 4)


def select() -> int:
    if FREEZE.exists():
        raise SystemExit("freeze exists; never rewritten")
    Dv = Data("dev")
    models = [m for m in M if Dv.has_forced[m]]
    auc = {m: round(wauc(Dv.S[m], Dv.y.astype(int), np.ones(len(Dv.ids))), 4) for m in models}
    fca = {m: round(float(Dv.forced_ok[m][Dv.y].mean()), 4) for m in models}
    tau_opt, dev_joint = {}, {}
    for d in models:
        for c in models:
            t = fit_tau_opt(Dv, d, c)
            ok, _ = Dv.router(d, c, t)
            tau_opt[f"{d}|{c}"] = t
            dev_joint[f"{d}|{c}"] = round(float(ok.mean()), 4)
    singles = {m: dev_joint[f"{m}|{m}"] for m in models}
    best_single = max(singles, key=singles.get)
    best_det = max(auc, key=auc.get)
    best_cho = max(fca, key=fca.get)
    best_combo = max(dev_joint, key=dev_joint.get)
    greedy_dev = {m: round(float(Dv.greedy_ok[m].mean()), 4) for m in M}
    conv_rate = float(Dv.greedy_called["S-conv"].mean())
    F = {"decision": "D-090", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "score": "S1 first-token (S2/S3 invalid: post-constraint log-probs)",
         "dev_auroc": auc, "dev_forced_choice_accuracy": fca, "dev_joint_greedy": greedy_dev, "dev_joint_router": dev_joint, "tau_dev_optimal": tau_opt,
         "best_single_calibrated": best_single, "best_single_greedy": max(greedy_dev, key=greedy_dev.get),
         "R3_primary": {"detector": best_det, "chooser": best_cho, "tau": tau_opt[f"{best_det}|{best_cho}"]},
         "dev_selected_combination": {"pair": best_combo, "tau": tau_opt[best_combo]},
         "user_primary": {"detector": "S-HN", "chooser": "S-conv", "tau": tau_opt["S-HN|S-conv"]},
         "R1": {"S-conv_dev_greedy_call_rate": round(conv_rate, 4), "tau_S-HN_matched": fit_tau_rate(Dv.S["S-HN"], conv_rate)},
         "downward": {"S-HN_dev_greedy_call_rate": round(float(Dv.greedy_called["S-HN"].mean()), 4),
                      "tau_S-conv_matched": fit_tau_rate(Dv.S["S-conv"], float(Dv.greedy_called["S-HN"].mean()))},
         "forced_invalid_dev": {m: Dv.forced_invalid[m] for m in models},
         "input_sha256": {p.name: sha(p) for p in sorted((D7 / "sealed").glob("t1.*.jsonl"))} | {p.name: sha(p) for p in sorted(D7.glob("t1.*.jsonl"))},
         "code_sha256": sha(Path(__file__))}
    FREEZE.write_text(json.dumps(F, indent=1) + "\n")
    print(json.dumps({k: F[k] for k in ("best_single_calibrated", "R3_primary", "dev_selected_combination", "user_primary", "R1")}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    if a.select:
        return select()
    F = json.loads(FREEZE.read_text())
    for n, v in F["input_sha256"].items():
        p = (D7 / "sealed" / n) if (D7 / "sealed" / n).exists() else D7 / n
        assert sha(p) == v, f"input changed after freeze: {n}"
    Dv, De = Data("dev"), Data("eval")
    models = [m for m in M if De.has_forced[m]]
    OUT = {"decision": "D-090", "freeze": F["frozen_utc"], "analysis_code_changed_after_freeze": sha(Path(__file__)) != F["code_sha256"],
           "status": "diagnostic (N2 eval previously inspected); thresholds and selections from dev only"}
    tool = De.y
    # ---------------------------------------------------------------- Decision 2: forced-choice accuracy (all tool items)
    fc = {}
    for m in models:
        ii = np.flatnonzero(tool)
        fc[m] = {"all": cboot(De.forced_ok[m][ii].astype(float), De.cl[ii], De.G), "invalid_outputs": De.forced_invalid[m]}
        for K in (5, 10, 20, 50, 100):
            jj = np.flatnonzero(tool & (De.k == K))
            fc[m][f"K{K}"] = round(float(De.forced_ok[m][jj].mean()), 4)
        for tr in ("seen_tool", "unseen_tool", "unseen_family"):
            jj = np.flatnonzero(De.track == tr)
            fc[m][tr] = round(float(De.forced_ok[m][jj].mean()), 4)
        for fl, nm in ((True, "flagged"), (False, "unflagged")):
            jj = np.flatnonzero(tool & (De.flag == fl))
            fc[m][nm] = round(float(De.forced_ok[m][jj].mean()), 4)
        # greedy-vs-forced agreement where the greedy output was a tool
        fc[m]["greedy_tool_items_called"] = int((De.greedy_called[m] & tool).sum())
    OUT["forced_choice"] = fc

    def pdiff(a_, b_, mask):
        ii = np.flatnonzero(mask)
        return cboot(a_[ii].astype(float) - b_[ii].astype(float), De.cl[ii], De.G)
    OUT["forced_choice_paired"] = {f"{x} - {y}": pdiff(De.forced_ok[x], De.forced_ok[y], tool)
                                   for x, y in (("S-HN", "S-conv"), ("S-HN", "S-ctrl"), ("S-conv", "Base"), ("S-ctrl", "S-conv"), ("G-uni", "S-HN start"),
                                                ("G-dyn", "S-HN start"), ("G-anchor", "S-HN start"), ("S-HN-cur", "S-HN"), ("S-HN start", "S-HN"))
                                   if x in models and y in models}
    OUT["forced_choice_paired_K50_100"] = {f"{x} - {y}": pdiff(De.forced_ok[x], De.forced_ok[y], tool & (De.k >= 50))
                                           for x, y in (("S-HN", "S-conv"), ("G-uni", "S-HN start"), ("S-conv", "Base")) if x in models and y in models}
    # ---------------------------------------------------------------- Decision 1: AUROC, AUPRC, PR and risk-coverage curves
    allidx = np.arange(len(De.ids))
    OUT["call_detection"] = {m: {"auroc": auc_ci(De, m, allidx), "auprc": auprc(De.S[m], De.y),
                                 **{f"auroc_K{K}": round(wauc(De.S[m][De.k == K], De.y[De.k == K].astype(int), np.ones(int((De.k == K).sum()))), 4)
                                    for K in (5, 10, 20, 50, 100)}} for m in M}
    curves = {}
    for m in models:
        pts = []
        for q in np.linspace(0.30, 1.0, 36):
            t = np.quantile(De.S[m], 1 - q) if q < 1 else -1e9
            ok, call = De.router(m, m, t)
            ncalled = call.sum()
            tp = (call & De.y).sum()
            risk = float(((call & De.y & ~De.forced_ok[m]) | (call & ~De.y)).sum() / max(1, ncalled))
            pts.append({"coverage": round(float(call.mean()), 4), "call_precision": round(float(tp / max(1, ncalled)), 4),
                        "call_recall": round(float(tp / De.y.sum()), 4), "selective_risk": round(risk, 4), "joint": round(float(ok.mean()), 4),
                        "correct_tool": round(float(ok[De.y].mean()), 4), "no_call": round(float(ok[~De.y].mean()), 4)})
        cov = np.array([p["coverage"] for p in pts])
        rk = np.array([p["selective_risk"] for p in pts])
        o = np.argsort(cov)
        curves[m] = {"points": pts, "aurc_0.3_1.0": round(float(np.trapezoid(rk[o], cov[o]) / (cov[o][-1] - cov[o][0])), 4)}
    OUT["curves_eval_descriptive"] = curves
    # ---------------------------------------------------------------- matched call rates (both directions), dev-fitted tau

    def route_metrics(ok, call):
        return {"joint": round(float(ok.mean()), 4), "correct_tool": round(float(ok[De.y].mean()), 4), "no_call": round(float(ok[~De.y].mean()), 4),
                "call_rate": round(float(call.mean()), 4), "missed_call": round(float((~call & De.y).sum() / De.y.sum()), 4),
                "unnecessary_call": round(float((call & ~De.y).sum() / (~De.y).sum()), 4)}
    conv_ok, conv_call = De.greedy_ok["S-conv"], De.greedy_called["S-conv"]
    hn_ok, hn_call = De.greedy_ok["S-HN"], De.greedy_called["S-HN"]
    t_up = F["R1"]["tau_S-HN_matched"]
    up_ok, up_call = De.router("S-HN", "S-HN", t_up)
    t_dn = F["downward"]["tau_S-conv_matched"]
    dn_ok, dn_call = De.router("S-conv", "S-conv", t_dn)
    MC = {"upward_S-HN_to_S-conv_rate": {"tau": t_up, "router": route_metrics(up_ok, up_call), "S-conv_greedy": route_metrics(conv_ok, conv_call),
                                          "delta_joint": pdiff(up_ok, conv_ok, np.ones(len(De.ids), bool)),
                                          "delta_correct_tool": pdiff(up_ok, conv_ok, De.y), "delta_no_call": pdiff(up_ok, conv_ok, ~De.y)},
          "downward_S-conv_to_S-HN_rate": {"tau": t_dn, "router": route_metrics(dn_ok, dn_call), "S-HN_greedy": route_metrics(hn_ok, hn_call),
                                           "delta_joint": pdiff(dn_ok, hn_ok, np.ones(len(De.ids), bool)),
                                           "delta_correct_tool": pdiff(dn_ok, hn_ok, De.y), "delta_no_call": pdiff(dn_ok, hn_ok, ~De.y)}}
    # matched grid: every model as R(m, m, tau) at dev-fitted call rates 0.5 ... 0.95
    grid = {}
    for rate in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95):
        row = {}
        for m in models:
            t = fit_tau_rate(Dv.S[m], rate)
            ok, call = De.router(m, m, t)
            row[m] = route_metrics(ok, call)
        grid[f"{rate:.2f}"] = row
    MC["matched_grid_dev_rates"] = grid
    OUT["matched_call_rate"] = MC
    # R1
    d_ct = MC["upward_S-HN_to_S-conv_rate"]["delta_correct_tool"]
    OUT["R1"] = {"delta_correct_tool": d_ct, "no_call_router": MC["upward_S-HN_to_S-conv_rate"]["router"]["no_call"],
                 "no_call_S-conv": MC["upward_S-HN_to_S-conv_rate"]["S-conv_greedy"]["no_call"],
                 "holds": abs(d_ct[0]) <= 0.015 and MC["upward_S-HN_to_S-conv_rate"]["router"]["no_call"] >= MC["upward_S-HN_to_S-conv_rate"]["S-conv_greedy"]["no_call"]}
    # R2
    r2 = {k: OUT["forced_choice_paired"][k] for k in ("S-HN - S-conv", "G-uni - S-HN start") if k in OUT["forced_choice_paired"]}
    OUT["R2"] = {"pairs": r2, "any_ci_excludes_0": any(v[1][0] > 0 or v[1][1] < 0 for v in r2.values())}
    # ---------------------------------------------------------------- calibration-only baselines and combined routers (frozen)
    cal = {}
    for m in models:
        t = F["tau_dev_optimal"][f"{m}|{m}"]
        ok, call = De.router(m, m, t)
        cal[m] = {"tau": t, **route_metrics(ok, call), "greedy_joint": round(float(De.greedy_ok[m].mean()), 4)}
    OUT["calibration_only"] = cal
    bs_name = F["best_single_calibrated"]
    bs_ok, _ = De.router(bs_name, bs_name, F["tau_dev_optimal"][f"{bs_name}|{bs_name}"])
    combos = {"R3_primary": F["R3_primary"], "user_primary": F["user_primary"],
              "dev_selected": {"detector": F["dev_selected_combination"]["pair"].split("|")[0], "chooser": F["dev_selected_combination"]["pair"].split("|")[1],
                               "tau": F["dev_selected_combination"]["tau"]}}
    CR = {}
    rng = np.random.default_rng(1)
    dev_groups = {}
    for j, c in enumerate(Dv.cl):
        dev_groups.setdefault(c, []).append(j)
    dev_groups = list(dev_groups.values())
    ev_groups = {}
    for j, c in enumerate(De.cl):
        ev_groups.setdefault(c, []).append(j)
    ev_groups = list(ev_groups.values())
    for nm, c in combos.items():
        ok, call = De.router(c["detector"], c["chooser"], c["tau"])
        rec = {**c, "eval": route_metrics(ok, call)}
        for ref_nm, ref_ok in (("best_single_calibrated", bs_ok), ("S-conv_greedy", conv_ok), ("S-HN_greedy", hn_ok),
                               ("S-HN_calibrated", De.router("S-HN", "S-HN", F["tau_dev_optimal"]["S-HN|S-HN"])[0]),
                               ("S-conv_calibrated", De.router("S-conv", "S-conv", F["tau_dev_optimal"]["S-conv|S-conv"])[0])):
            rec[f"delta_vs_{ref_nm}"] = pdiff(ok, ref_ok, np.ones(len(De.ids), bool))
        # joint dev+eval bootstrap: refit both taus on resampled dev, evaluate on resampled eval
        ds = []
        for _ in range(1000):
            di = np.concatenate([dev_groups[g] for g in rng.integers(0, len(dev_groups), len(dev_groups))])
            ei = np.concatenate([ev_groups[g] for g in rng.integers(0, len(ev_groups), len(ev_groups))])
            tc = fit_tau_opt(Dv, c["detector"], c["chooser"], di)
            tb = fit_tau_opt(Dv, bs_name, bs_name, di)
            a_ok, _ = De.router(c["detector"], c["chooser"], tc)
            b_ok, _ = De.router(bs_name, bs_name, tb)
            ds.append(float(a_ok[ei].mean() - b_ok[ei].mean()))
        rec["delta_vs_best_single_with_threshold_uncertainty"] = [round(float(np.quantile(ds, .025)), 4), round(float(np.quantile(ds, .975)), 4)]
        CR[nm] = rec
    r3 = CR["R3_primary"]
    OUT["combined_routers"] = CR
    OUT["R3"] = {"best_single": bs_name, "delta": r3["delta_vs_best_single_calibrated"],
                 "delta_ci_with_threshold_uncertainty": r3["delta_vs_best_single_with_threshold_uncertainty"],
                 "passes": r3["delta_vs_best_single_calibrated"][0] >= 0.02 and r3["delta_vs_best_single_calibrated"][1][0] > 0}
    # ---------------------------------------------------------------- non-deployable diagnostic bounds
    bounds = {}
    for m in models:
        bounds[f"oracle_call_{m}_chooser"] = round(float(np.where(De.y, De.forced_ok[m], True).mean()), 4)   # perfect Decision 1
    best_eval_tau = {}
    for m in models:
        S = De.S[m]
        o = np.argsort(-S)
        gain = np.cumsum(np.where(De.y[o], De.forced_ok[m][o].astype(float), -1.0))
        best_eval_tau[m] = round(float(((~De.y).sum() + max(0.0, gain.max())) / len(De.ids)), 4)
    bounds["eval_optimal_tau_single"] = best_eval_tau
    OUT["diagnostic_bounds_not_deployable"] = bounds
    # ---------------------------------------------------------------- inference cost (measured latencies, N7-B and stored greedy)
    lat = {}
    for m in models:
        f = load(D7 / "sealed" / f"t1.{M[m][2]}.R_name.eval.jsonl")
        g = load(f"{M[m][1]}.R_name.eval.jsonl")
        lat[m] = {"forced_request_s_median": round(float(np.median([r["latency_a"] for r in f.values()])), 4),
                  "greedy_request_s_median": round(float(np.median([r["latency_a"] for r in g.values()])), 4)}
    OUT["latency"] = lat
    # ---------------------------------------------------------------- R4 + per-K decomposition of greedy errors on tool items
    R4 = {}
    for m in models:
        rr = {}
        for K in (5, 10, 20, 50, 100):
            jj = tool & (De.k == K)
            missed = jj & ~De.greedy_called[m]
            wrong = jj & De.greedy_called[m] & ~De.greedy_ok[m]
            rr[f"K{K}"] = {"forced_acc": round(float(De.forced_ok[m][jj].mean()), 4), "auroc": OUT["call_detection"][m][f"auroc_K{K}"],
                           "greedy_missed": round(float(missed.sum() / jj.sum()), 4), "greedy_wrong": round(float(wrong.sum() / jj.sum()), 4),
                           "missed_but_forced_correct": round(float((missed & De.forced_ok[m]).sum() / max(1, missed.sum())), 4)}
        R4[m] = rr
    OUT["R4_by_K"] = R4
    (ROOT / "results/PT_N7B_analysis.json").write_text(json.dumps(OUT, indent=1) + "\n")
    print(json.dumps({k: OUT[k] for k in ("R1", "R2", "R3")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
