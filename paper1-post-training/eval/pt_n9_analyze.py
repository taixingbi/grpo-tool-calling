"""Paper 1 / N9-F, N9-G (D-092): dev-only checkpoint selection (freeze) and the registered pilot analysis. PREPARED.

  python pt_n9_analyze.py --select   reads only N9-dev forced-choice outputs -> results/PT_N9_freeze.json (+ window/n9_sel.txt)
  python pt_n9_analyze.py            registered analysis (requires the freeze; verifies sealed sha256) -> results/PT_N9_analysis.json
Run directory (results/pt_runs/n9/):
  dev.<arm>_<step>.R_name.n9_dev.jsonl            pt_eval --forced-only, every saved checkpoint of every arm
  sealed/diag.<model>.R_name.n9_diag.jsonl         pt_eval --forced-only, selected models (e0 = original SFT, e1, e1w, e2[, e3])
  sealed/n2.<model>.R_name.eval.jsonl              pt_eval --forced (greedy joint routing + forced choice) on the N2 eval split
  sealed/score.<model>.diag.jsonl, score.<model>.dev.jsonl   pt_n9_score.py (teacher-forced, unconstrained)
  train/<arm>/run_summary.json                     pt_n9_train.py compute accounting
Selection rule (all arms identical): the saved checkpoint with the highest forced-choice accuracy over all N9-dev items;
ties -> the later step. Registered criteria: reports/PT_N9G_preregistered_pilot_plan.md (constants below; frozen).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/pt_runs/n9"
ARMS = ("e1", "e1w", "e2", "e3")
B, BOOT_SEED = 10000, 92003
CRIT = {"H1_min_pp": 3.0, "nocall_noninferiority_pp": -3.0, "unseen_noninferiority_pp": -2.0, "matched_call_rate_min_pp": -1.0,
        "compute_ratio_max": 1.25, "primary_k": (50, 100), "primary_density": "high"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(l) for l in open(p)]


def correct(r):
    return float(r.get("forced_outcome") == "correct_tool")


def pid_of(item_id):
    """request id of an N9 / N2 item id (n9.diag.seen_tool.p012345.k50.high -> p012345)"""
    return next(x for x in item_id.split(".") if x.startswith("p") and x[1:].isdigit())


def paired_boot(ya, yb, ids, seed=BOOT_SEED, n_boot=B, cluster=pid_of):
    """request-clustered bootstrap of mean(ya) - mean(yb) over the common ids -> (diff, lo, hi, n_items, n_clusters)"""
    ids = [i for i in ids if i in ya and i in yb]
    cl = collections.defaultdict(list)
    for i in ids:
        cl[cluster(i)].append(ya[i] - yb[i])
    keys = sorted(cl)
    s = np.array([sum(cl[k]) for k in keys])
    n = np.array([len(cl[k]) for k in keys])
    d = s.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {"diff_pp": round(100 * d, 2), "ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)], "items": int(n.sum()), "clusters": len(keys)}


def select(run=RUN, out=ROOT / "results/PT_N9_freeze.json"):
    sel, table = {}, {}
    for arm in ARMS:
        accs = {}
        for p in sorted(run.glob(f"dev.{arm}_*.R_name.n9_dev.jsonl")):
            step = int(p.name.split(".")[1].split("_")[-1])
            rs = rows(p)
            accs[step] = sum(map(correct, rs)) / len(rs)
        if not accs:
            continue
        best = max(accs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        sel[arm] = best
        table[arm] = {str(k): round(v, 4) for k, v in sorted(accs.items())}
    sealed = {p.name: sha(p) for p in sorted((run / "sealed").glob("*.jsonl"))} if (run / "sealed").exists() else {}
    fr = {"decision": "D-092", "selection_rule": "max N9-dev forced-choice accuracy; ties -> later step", "selected_step": sel,
          "dev_accuracy": table, "criteria": CRIT, "analysis_code_sha256": sha(__file__),
          "sealed_files_at_freeze": sealed, "note": "written before any N9 diag / N2 eval output of the selected models is read"}
    Path(out).write_text(json.dumps(fr, indent=1) + "\n")
    (ROOT / "window").mkdir(exist_ok=True)
    (ROOT / "window/n9_sel.txt").write_text(" ".join(f"{a}={s}" for a, s in sel.items()) + "\n")
    return fr


def s1(r):
    pc, pn = r.get("p_call"), r.get("p_nc")
    if pc is None or pn is None:
        return None
    return math.log(max(pc, 1e-12)) - math.log(max(pn, 1e-12))


def matched_call_rate(ref, oth):
    """correct-tool rate of `oth` thresholded (downward, exact) to the call rate of `ref` on N2 eval tool+NO_CALL items"""
    called = lambda r: r["pred"] not in ("NO_CALL", "INVALID", "SKIPPED")  # noqa: E731
    rate = np.mean([called(r) for r in ref.values()])
    sc = sorted((s1(r) for r in oth.values() if s1(r) is not None), reverse=True)
    tau = sc[max(0, int(round(rate * len(sc))) - 1)]
    tool = [i for i in oth if oth[i]["label"] == "tool"]
    yo = {i: float(oth[i]["pred"] not in ("NO_CALL", "INVALID") and s1(oth[i]) is not None and s1(oth[i]) >= tau and oth[i]["outcome"] == "correct_tool") for i in tool}
    yr = {i: float(ref[i]["outcome"] == "correct_tool") for i in tool if i in ref}
    return paired_boot(yo, yr, tool)


def analyze(run=RUN, fr_p=ROOT / "results/PT_N9_freeze.json", out=None):
    fr = json.loads(Path(fr_p).read_text())
    for name, h in fr["sealed_files_at_freeze"].items():
        assert sha(run / "sealed" / name) == h, f"sealed file changed after the freeze: {name}"
    for reg_name in ("SEALED.json", "SEALED_SCORES.json"):     # hashes recorded at collection (pt_eval / pt_n9_score)
        rp = run / "sealed" / reg_name
        if rp.exists():
            for name, v in json.loads(rp.read_text()).items():
                if (run / "sealed" / name).exists():
                    assert sha(run / "sealed" / name) == v["sha256"], f"sealed file differs from its collection hash: {name}"
    items = {e["id"]: e for e in map(json.loads, open(ROOT / "data/processed/pt/n9/diag.jsonl"))}
    models = [m for m in ("e0",) + ARMS if (run / f"sealed/diag.{m}.R_name.n9_diag.jsonl").exists()]
    Y = {m: {r["id"]: correct(r) for r in rows(run / f"sealed/diag.{m}.R_name.n9_diag.jsonl")} for m in models}
    prim = [i for i, e in items.items() if e["k"] in CRIT["primary_k"] and e["n9"]["density"] == CRIT["primary_density"]]
    res = {"decision": "D-092", "freeze": fr["selected_step"], "models": models, "primary_subset_items": len(prim)}
    acc = lambda m, ids: round(100 * np.mean([Y[m][i] for i in ids if i in Y[m]]), 2)  # noqa: E731
    res["accuracy_primary"] = {m: acc(m, prim) for m in models}
    H1 = paired_boot(Y["e2"], Y["e1"], prim)
    H1["pass"] = H1["diff_pp"] >= CRIT["H1_min_pp"] and H1["ci95_pp"][0] > 0
    H2 = paired_boot(Y["e2"], Y["e1w"], prim) if "e1w" in Y else None
    if H2:
        H2["tested"] = H1["pass"]                               # fixed sequence: H2 only if H1 passes
        H2["pass"] = H1["pass"] and H2["ci95_pp"][0] > 0
    C3 = {k: paired_boot(Y["e2"], Y["e1"], [i for i in prim if items[i]["k"] == k]) for k in CRIT["primary_k"]}
    c3 = all(v["diff_pp"] > 0 for v in C3.values())
    # C4: teacher-forced pairwise near-duplicate discrimination + matched call rate on N2 eval
    sc = {}
    for m in ("e1", "e2"):
        p = run / f"sealed/score.{m}.diag.jsonl"
        if p.exists():
            sc[m] = {r["id"]: float(np.mean(r["nd_wins"])) for r in rows(p) if r["nd_wins"]}
    C4 = {"pairwise_nd": paired_boot(sc["e2"], sc["e1"], [i for i in prim if i in sc.get("e1", {})]) if len(sc) == 2 else None}
    n2 = {m: {r["id"]: r for r in rows(run / f"sealed/n2.{m}.R_name.eval.jsonl")} for m in models if (run / f"sealed/n2.{m}.R_name.eval.jsonl").exists()}
    if "e1" in n2 and "e2" in n2:
        C4["matched_call_rate_correct_tool_vs_e1"] = matched_call_rate(n2["e1"], n2["e2"])
    c4 = bool(C4["pairwise_nd"] and C4["pairwise_nd"]["diff_pp"] > 0 and C4.get("matched_call_rate_correct_tool_vs_e1", {}).get("diff_pp", -99) >= CRIT["matched_call_rate_min_pp"])
    # C5: non-degradation on N2 eval
    C5 = {}
    if "e1" in n2 and "e2" in n2:
        nc = [i for i, r in n2["e1"].items() if r["label"] == "no_call"]
        f = lambda m, i: float(n2[m][i]["outcome"] == "correct_no_call")  # noqa: E731
        C5["nocall_acc"] = paired_boot({i: f("e2", i) for i in nc}, {i: f("e1", i) for i in nc}, nc)
        for tr in ("unseen_tool", "unseen_family"):
            ids = [i for i, r in n2["e1"].items() if r["track"] == tr]
            C5[f"{tr}_tool_acc"] = paired_boot({i: float(n2["e2"][i]["outcome"] == "correct_tool") for i in ids},
                                               {i: float(n2["e1"][i]["outcome"] == "correct_tool") for i in ids}, ids)
    c5 = bool(C5) and C5["nocall_acc"]["diff_pp"] >= CRIT["nocall_noninferiority_pp"] and all(
        C5[k]["diff_pp"] >= CRIT["unseen_noninferiority_pp"] for k in ("unseen_tool_tool_acc", "unseen_family_tool_acc"))
    # C6: compute
    comp = {}
    for arm in ARMS:
        p = run / f"train/{arm}/run_summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            comp[arm] = {k: s.get(k) for k in ("train_s", "gpu_hours", "optimizer_steps", "forward_backward_passes", "tokens_forward",
                                               "supervised_tokens", "candidate_scoring_tokens", "gpu_max_reserved_gb")}
    ratio = comp["e2"]["train_s"] / comp["e1"]["train_s"] if "e1" in comp and "e2" in comp else None
    c6 = ratio is not None and ratio <= CRIT["compute_ratio_max"]
    res.update(H1=H1, H2=H2, C3_by_k=C3, C3_pass=c3, C4=C4, C4_pass=c4, C5=C5, C5_pass=c5, compute=comp, C6_ratio=ratio, C6_pass=c6)
    # descriptive (not gating)
    desc = {}
    for m in models:
        cell = collections.defaultdict(list)
        for i, e in items.items():
            if i in Y[m]:
                cell[f"k{e['k']}:{e['n9']['density']}"].append(Y[m][i])
                cell[f"flag{int(e['provenance']['flag_ambiguous'])}:k{e['k']}"].append(Y[m][i])
        desc[m] = {k: round(100 * np.mean(v), 2) for k, v in sorted(cell.items())}
        hi = {i: Y[m][i] for i, e in items.items() if e["n9"]["density"] == "high" and i in Y[m]}
        lo = {i: Y[m][i[: -len("high")] + "low"] for i in hi if i[: -len("high")] + "low" in Y[m]}   # same triple, low density
        desc[m]["within_triple_high_minus_low_pp"] = paired_boot(hi, lo, list(hi))["diff_pp"]
    res["descriptive"] = desc
    unflag = [i for i in prim if not items[i]["provenance"]["flag_ambiguous"]]
    no_uncl = [i for i in prim if items[i]["n9"].get("n_unclassified_nd", 0) == 0]
    res["sensitivity"] = {"H1_unflagged_only": paired_boot(Y["e2"], Y["e1"], unflag),
                          "H1_no_unclassified_near_duplicate": paired_boot(Y["e2"], Y["e1"], no_uncl),
                          "H1_gold_clustered": paired_boot(Y["e2"], Y["e1"], prim, cluster=lambda i: items[i]["gold_name"])}
    if "e3" in Y:
        res["exploratory_e3_vs_e1"] = paired_boot(Y["e3"], Y["e1"], prim)
        res["exploratory_e3_vs_e1w"] = paired_boot(Y["e3"], Y["e1w"], prim) if "e1w" in Y else None
    go = H1["pass"] and bool(H2 and H2["pass"]) and c3 and c4 and c5 and c6
    res["outcome"] = ("GO: replicate with 3 seeds" if go else
                      "NO-GO: gain attributable to supervision weight (H2 fails)" if H1["pass"] and not (H2 and H2["pass"]) else
                      "CONDITIONAL: H1 passes, a secondary criterion fails" if H1["pass"] else "NO-GO: primary criterion fails")
    conv = lambda o: o.item() if isinstance(o, np.generic) else str(o)  # noqa: E731
    Path(out or ROOT / "results/PT_N9_analysis.json").write_text(json.dumps(res, indent=1, default=conv) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    print(json.dumps(select() if a.select else analyze(), indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
