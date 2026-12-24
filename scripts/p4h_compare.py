"""Phase 4-H analysis (pre-registered in D-063 / D-064 before any P4-H candidate existed).

  python scripts/p4h_compare.py [--out results/P4H_comparison.json]
Window 1 (results/p4h_runs/w1): references t3s43 (H0), s20w, e2, d020, base; candidates h1, h2s42, h2s43, h2s44.
Window 2 (results/p4h_runs/w2): h3 (H2 recipe from s20w, secondary, D-064).
Sets: P4-H dev (diagnostic), P4-H confirm env (primary) and plain (secondary); fresh external subsets (GSM8K,
IFEval, NQ-Open, GSM8K-with-tools executed); regression checks (P4-F confirm env, P4-G confirm env, BFCL MT odd,
BFCL ST holdout). H2 = per-task mean over seeds 42/43/44 (D-063); no seed or checkpoint selection.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p2_evaluate import official  # noqa: E402
from scripts.p3_general_suite import score_row  # noqa: E402
from scripts.p4_final_compare import paired  # noqa: E402
from scripts.p4f_metrics import bfcl_mt, env_termination, gsm_correct, gsm_tools, rate  # noqa: E402
from scripts.p4g_compare import summarize as g_summarize  # noqa: E402
from src.evaluation import p4h_semantic as SEM  # noqa: E402

W1, W2 = ROOT / "results/p4h_runs/w1", ROOT / "results/p4h_runs/w2"
REFS = ["t3s43", "s20w", "e2", "d020", "base"]
SEEDS = ["h2s42", "h2s43", "h2s44"]
CANDS = ["h1", *SEEDS, "h3"]
TASKS = {"dev": "data/processed/p4h/dev_tasks.jsonl", "confirm": "data/processed/p4h/confirm_tasks.jsonl",
         "confirmplain": "data/processed/p4h/confirm_tasks.jsonl", "p4fconfirm": "data/processed/p4f/confirm_tasks.jsonl",
         "p4gconfirm": "data/processed/p4g/confirm_tasks.jsonl", "gsmfresh": "data/processed/p4h/gsm_tools_fresh_tasks.jsonl"}
GEN = ROOT / "data/processed/p4h/general_fresh_prompts.jsonl"
MT = ROOT / "data/processed/p4f/bfcl_mt_confirm_entries.jsonl"
E2_ST, E2_MT = 0.7521, 0.035   # P4-F window 2 (D-063: reported references)


def rows_of(m, s):
    for d in (W1, W2):
        p = d / f"{m}_{s}.jsonl"
        if p.exists():
            return [json.loads(l) for l in open(p)]
    return None


def tasks_of(s):
    return {(t := json.loads(l))["task_id"]: t for l in open(ROOT / TASKS[s])}


def p4h_metrics(rows, tasks):
    s = SEM.summarize(rows, tasks)
    term = env_termination(rows, tasks)
    tool = [r for r in rows if tasks[r["task_id"]]["hidden"]["expected_decision"] == "tool"]
    multi = [r for r in rows if tasks[r["task_id"]]["hidden"].get("multi_step")]
    retry = [r for r in rows if tasks[r["task_id"]]["family"] == "H14_transient_retry"]
    perm = [r for r in rows if tasks[r["task_id"]]["family"] == "H15_permanent_failure"]
    notool = [r for r in rows if tasks[r["task_id"]]["family"] == "H13_no_tool_context"]
    att = lambda r: [x for x in r["trace"] if not (x["status"] == "error" and x["error"]["code"] == "EPISODE_TERMINATED")]  # noqa: E731
    seen, rep = set(), 0
    for r in rows:
        seen = set()
        for x in att(r):
            k = (x["tool"], json.dumps(x.get("arguments"), sort_keys=True, default=str))
            if x["status"] == "ok":
                rep += k in seen
                seen.add(k)
    sr = lambda xs: round(sum(r["validation"]["success"] for r in xs) / len(xs), 4) if xs else None  # noqa: E731
    return s | {"unseen_tool_success": sr(tool), "n_tool": len(tool), "multi_step_completion": sr(multi), "n_multi": len(multi),
                "retry_recovery": sr(retry), "permanent_failure_success": sr(perm),
                "no_tool_any_call": round(sum(bool(att(r)) for r in notool) / len(notool), 4) if notool else None,
                "premature_termination": term["premature_termination"]["rate"], "correct_termination": term["correct_termination"]["rate"],
                "force_termination": term["force_termination"]["rate"], "calls_per_episode": term["calls_per_episode"],
                "repeated_identical_per_100": round(100 * rep / len(rows), 2)}


def per_task_success(rows, subset=None):
    return {r["task_id"]: int(r["validation"]["success"]) for r in rows if subset is None or r["task_id"] in subset}


def seed_mean(dicts):
    ids = set.intersection(*[set(d) for d in dicts])
    return {i: sum(d[i] for d in dicts) / len(dicts) for i in ids}


def common(a, b):
    ids = set(a) & set(b)
    return {i: a[i] for i in ids}, {i: b[i] for i in ids}


def pair(a, b, clus=None):
    """Paired delta (B - A) with a clustered bootstrap CI. Binary inputs: also McNemar (via paired()). Seed-mean
    inputs (0, 1/3, 2/3, 1) have no McNemar test: delta and CI only."""
    import collections

    from scripts.p4_final_compare import boot_ci
    A, B = common(a, b)
    if not A:
        return None
    if all(float(v) in (0.0, 1.0) for v in list(A.values()) + list(B.values())):
        return paired({i: bool(v) for i, v in A.items()}, {i: bool(v) for i, v in B.items()}, cluster_of=clus.get if clus else None)
    ids = sorted(A)
    d = [float(B[i]) - float(A[i]) for i in ids]
    cl = None
    if clus:
        cl = collections.defaultdict(list)
        for k, i in enumerate(ids):
            cl[clus.get(i)].append(k)
    return {"n": len(ids), "ref": round(sum(A[i] for i in ids) / len(ids), 4), "new": round(sum(B[i] for i in ids) / len(ids), 4),
            "delta_pp": round(100 * sum(d) / len(d), 2), "ci95_pp": boot_ci(d, cl), "mcnemar_p": None,
            **({"n_clusters": len(cl)} if cl else {})}


def general_scores(m):
    p = None
    for d in (W1, W2):
        if (d / f"{m}_generalfresh.jsonl").exists():
            p = d / f"{m}_generalfresh.jsonl"
    if not p:
        return None
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    return {r["id"]: (prompts[r["id"]]["suite"], score_row(prompts[r["id"]], r["completion"])) for r in map(json.loads, open(p))}


def bfcl_mt_scores(m):
    for d in (W1, W2):
        p = d / f"{m}_bfcl_mt_confirm.jsonl"
        if p.exists():
            dst = d / f"{m}_bfcl_mt_confirm.scored.jsonl"
            if not dst.exists():
                subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "scripts/bfcl_mt/score.py", "score", str(MT), str(p), str(dst)],
                               cwd=ROOT, check=True)
            ro = [json.loads(l) for l in open(p)]
            sc = {r["id"]: r for r in map(json.loads, open(dst))}
            return ro, sc
    return None


def bfcl_st(m):
    for d, pre in ((W1, "p4h_w1"), (W2, "p4h_w2")):
        p = d / f"{pre}_bfclho_{m}.jsonl"
        if p.exists():
            return {i: int(bool(r["valid"])) for i, r in official(p).items()}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/P4H_comparison.json")
    a = ap.parse_args()
    models = REFS + CANDS
    out = {"design": "D-063 / D-064", "sets": {}, "external": {}, "pairs": {}, "seed_level": {}, "gates": {}, "notes": []}
    T = {s: tasks_of(s) for s in TASKS}
    clus = {s: {tid: t["template"] for tid, t in T[s].items()} for s in T}
    R = {s: {m: rows_of(m, s) for m in models} for s in TASKS}
    for s in ("dev", "confirm", "confirmplain"):
        out["sets"][s] = {m: p4h_metrics(rs, T[s]) for m, rs in R[s].items() if rs}
    for s in ("p4fconfirm", "p4gconfirm"):
        out["sets"][s] = {}
        for m, rs in R[s].items():
            if rs:
                g = g_summarize(rs, T[s])
                out["sets"][s][m] = {k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in g.items()
                                     if k not in ("by_family", "overhead", "invocation")}
    # ---- externals
    ext = out["external"]
    ext["gsm_tools_fresh"], gsm_pt = {}, {}
    for m, rs in R["gsmfresh"].items():
        if rs:
            ext["gsm_tools_fresh"][m] = {k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in gsm_tools(rs, T["gsmfresh"]).items()}
            gsm_pt[m] = {r["task_id"]: int(r["termination_reason"] == "final_answer" and
                                           gsm_correct(r["final_answer"], T["gsmfresh"][r["task_id"]]["hidden"]["checks"][0]["any_of"][0])) for r in rs}
    gen = {m: general_scores(m) for m in models}
    ext["general_fresh"], gen_pt = {}, {}
    for m, g in gen.items():
        if not g:
            continue
        gen_pt[m] = {}
        for suite in ("gsm8k", "ifeval", "nq_open"):
            d = {i: int(sc["correct"]) for i, (su, sc) in g.items() if su == suite}
            gen_pt[m][suite] = d
            ext["general_fresh"].setdefault(suite, {})[m] = round(sum(d.values()) / len(d), 4)
    ext["bfcl_mt_odd"], mt_pt, scen = {}, {}, {}
    for m in models:
        x = bfcl_mt_scores(m)
        if x:
            ro, sc = x
            ext["bfcl_mt_odd"][m] = {k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in bfcl_mt(ro, sc).items()}
            mt_pt[m] = {r["id"]: int(bool(sc[r["id"]]["valid"])) for r in ro}
            scen.update({r["id"]: r["scenario"] for r in ro})
    ext["bfcl_st_holdout"], st_pt = {"e2_p4f_window": E2_ST}, {}
    for m in models:
        x = bfcl_st(m)
        if x:
            st_pt[m] = x
            ext["bfcl_st_holdout"][m] = round(sum(x.values()) / len(x), 4)
    # ---- H2 seed aggregation (per-task means)
    def agg(dicts_by_model):
        ds = [dicts_by_model[s] for s in SEEDS if dicts_by_model.get(s)]
        return seed_mean(ds) if len(ds) == len(SEEDS) else None
    pt = {}
    for s in ("dev", "confirm", "confirmplain", "p4fconfirm", "p4gconfirm"):
        pt[s] = {m: per_task_success(rs) for m, rs in R[s].items() if rs}
        pt[s + ":semantic"] = {m: SEM.per_task(rs, T[s], "semantic_ok") for m, rs in R[s].items() if rs and s in ("dev", "confirm", "confirmplain")}
        pt[s + ":clarify"] = {m: SEM.per_task(rs, T[s], "clarify_correct") for m, rs in R[s].items() if rs and s in ("dev", "confirm", "confirmplain")}
    for k in list(pt):
        h2 = agg(pt[k])
        if h2:
            pt[k]["h2"] = h2
    for d in (gsm_pt, mt_pt, st_pt):
        h2 = agg(d)
        if h2:
            d["h2"] = h2
    gen_h2 = {suite: agg({m: gen_pt[m][suite] for m in gen_pt}) for suite in ("gsm8k", "ifeval", "nq_open")}
    if all(gen_h2.values()):
        gen_pt["h2"] = gen_h2
    # seed-averaged metric summaries (mean of per-seed metrics) for every set
    for s, S in out["sets"].items():
        seeds = [S[x] for x in SEEDS if x in S]
        if len(seeds) == len(SEEDS):
            S["h2_mean"] = {k: round(statistics.mean(v[k] for v in seeds), 4) for k in seeds[0]
                            if all(isinstance(v.get(k), (int, float)) and not isinstance(v.get(k), bool) for v in seeds)}
            S["h2_sd"] = {k: round(statistics.pstdev(v[k] for v in seeds), 4) for k in S["h2_mean"]}
    for e in ("gsm_tools_fresh", "bfcl_mt_odd"):
        seeds = [ext[e][x] for x in SEEDS if x in ext[e]]
        if len(seeds) == len(SEEDS):
            ext[e]["h2_mean"] = {k: round(statistics.mean(v[k] for v in seeds), 4) for k in seeds[0] if isinstance(seeds[0][k], (int, float))}
    for suite, S in ext["general_fresh"].items():
        if all(x in S for x in SEEDS):
            S["h2_mean"] = round(statistics.mean(S[x] for x in SEEDS), 4)
    if all(x in ext["bfcl_st_holdout"] for x in SEEDS):
        ext["bfcl_st_holdout"]["h2_mean"] = round(statistics.mean(ext["bfcl_st_holdout"][x] for x in SEEDS), 4)
    # ---- pairs
    P = out["pairs"]
    comps = [("t3s43", "h2"), ("t3s43", "h1"), *[("t3s43", x) for x in SEEDS], ("s20w", "h3"), ("t3s43", "h3"), ("h2", "h3"),
             ("t3s43", "s20w"), ("t3s43", "e2"), ("t3s43", "base"), ("t3s43", "d020"), ("e2", "h2"), ("base", "h2")]
    for x, y in comps:
        key = f"{x}->{y}"
        p = {}
        for s in ("dev", "confirm", "confirmplain", "p4fconfirm", "p4gconfirm"):
            if x in pt[s] and y in pt[s]:
                p[f"{s}:success"] = pair(pt[s][x], pt[s][y], clus[s])
            for kk in ("semantic", "clarify"):
                d = pt.get(f"{s}:{kk}", {})
                if x in d and y in d:
                    p[f"{s}:{kk}"] = pair(d[x], d[y], clus[s])
            if s in ("confirm", "dev") and x in pt[s] and y in pt[s]:
                tool = {i for i, t in T[s].items() if t["hidden"]["expected_decision"] == "tool"}
                multi = {i for i, t in T[s].items() if t["hidden"].get("multi_step")}
                p[f"{s}:unseen_tool_success"] = pair({i: v for i, v in pt[s][x].items() if i in tool},
                                                     {i: v for i, v in pt[s][y].items() if i in tool}, clus[s])
                p[f"{s}:multi_step"] = pair({i: v for i, v in pt[s][x].items() if i in multi},
                                            {i: v for i, v in pt[s][y].items() if i in multi}, clus[s])
        if x in gsm_pt and y in gsm_pt:
            p["gsm_tools_fresh"] = pair(gsm_pt[x], gsm_pt[y])
        if x in mt_pt and y in mt_pt:
            p["bfcl_mt_odd"] = pair(mt_pt[x], mt_pt[y], scen)
        if x in st_pt and y in st_pt:
            p["bfcl_st_holdout"] = pair(st_pt[x], st_pt[y])
        if x in gen_pt and y in gen_pt:
            for suite in ("gsm8k", "ifeval", "nq_open"):
                p[f"general_fresh:{suite}"] = pair(gen_pt[x][suite], gen_pt[y][suite])
        P[key] = {k: v for k, v in p.items() if v}
    # ---- seed level (H0 -> each seed)
    for k in ("confirm:success", "confirm:semantic", "confirm:clarify", "dev:success", "dev:semantic"):
        vals = {x: P.get(f"t3s43->{x}", {}).get(k, {}).get("delta_pp") for x in SEEDS}
        if all(v is not None for v in vals.values()):
            out["seed_level"][k] = {"per_seed_delta_pp": vals, "mean": round(statistics.mean(vals.values()), 2),
                                    "sd": round(statistics.pstdev(vals.values()), 2),
                                    "same_sign": len({v > 0 for v in vals.values()}) == 1 and all(v != 0 for v in vals.values())}
    # ---- D-063 gates (H2 seed mean vs H0), and the same gates descriptively for each seed, H1, and H3 vs s20w
    def gates(cand, ref):
        S = out["sets"]
        c = lambda s: S[s].get(cand if cand != "h2" else "h2_mean")  # noqa: E731
        r = lambda s: S[s].get(ref)  # noqa: E731
        if not c("confirm") or not r("confirm"):
            return None
        pp = P.get(f"{ref}->{cand}", {})
        dd = lambda k, s="confirm": round(100 * (c(s)[k] - r(s)[k]), 3) if c(s) and r(s) and c(s).get(k) is not None and r(s).get(k) is not None else None  # noqa: E731
        h0dev = S["dev"].get(ref, {}).get("clarification_accuracy")
        headroom = h0dev is not None and h0dev < 0.85
        g = {}
        g["1_semantic_ge_+5"] = {"delta_pp": dd("semantic_arg_accuracy"), "pass": (dd("semantic_arg_accuracy") or -99) >= 5,
                                 "ci95_pp": pp.get("confirm:semantic", {}).get("ci95_pp")}
        thr = 5.0 if headroom else -3.0
        g["2_clarification"] = {"delta_pp": dd("clarification_accuracy"), "ref_dev_clarification_accuracy": h0dev,
                                "headroom": headroom, "threshold_pp": thr, "pass": (dd("clarification_accuracy") or -99) >= thr}
        h0dev_v = S["dev"].get(ref, {}).get("posthoc_clarification_accuracy_v")
        thr_v = 5.0 if (h0dev_v is not None and h0dev_v < 0.85) else -3.0
        g["2_posthoc_clarification_validator_criterion"] = {
            "delta_pp": dd("posthoc_clarification_accuracy_v"), "ref_dev": h0dev_v, "threshold_pp": thr_v,
            "would_pass": (dd("posthoc_clarification_accuracy_v") or -99) >= thr_v,
            "note": "POST-HOC implementation correction (clarification detected with the validator's criterion); "
                    "found after the confirm results; NOT the registered gate and not counted in n_passed"}
        g["3_success_ge_+5"] = {"delta_pp": dd("success"), "pass": (dd("success") or -99) >= 5, "ci95_pp": pp.get("confirm:success", {}).get("ci95_pp")}
        g["4_unseen_tool_ge_-5"] = {"delta_pp": dd("unseen_tool_success"), "pass": (dd("unseen_tool_success") or -99) >= -5}
        g["5_multi_step_ge_-5"] = {"delta_pp": dd("multi_step_completion"), "pass": (dd("multi_step_completion") or -99) >= -5}
        rec = dd("failure_recovery_rate", "p4fconfirm")
        g["6_recovery_p4f_ge_-5"] = {"delta_pp": rec, "pass": rec is not None and rec >= -5,
                                     "p4h_H14_delta_pp": dd("retry_recovery")}
        u1, u2 = dd("no_tool_any_call"), dd("unnecessary_tool_call_rate", "p4fconfirm")
        g["7_unnecessary_le_+5"] = {"p4h_H13_delta_pp": u1, "p4f_env_delta_pp": u2,
                                    "pass": u1 is not None and u2 is not None and u1 <= 5 and u2 <= 5,
                                    "note": "P4-F metric computed on the env format only (the plain P4-F confirm format was not run in P4-H)"}
        g["8_premature_le_+3"] = {"delta_pp": dd("premature_termination"), "pass": (dd("premature_termination") if dd("premature_termination") is not None else 99) <= 3}
        stc = ext["bfcl_st_holdout"].get(cand if cand != "h2" else "h2_mean")
        str_ = ext["bfcl_st_holdout"].get(ref)
        g["9_bfcl_st_ge_ref_-1.5"] = {"cand": stc, "ref": str_, "pass": stc is not None and str_ is not None and stc >= str_ - 0.015,
                                      "within_3pp_of_e2_reported_only": stc is not None and stc >= E2_ST - 0.03}
        mtc = (ext["bfcl_mt_odd"].get(cand if cand != "h2" else "h2_mean") or {}).get("accuracy")
        mtr = (ext["bfcl_mt_odd"].get(ref) or {}).get("accuracy")
        g["10_bfcl_mt"] = {"cand": mtc, "ref": mtr, "pass": mtc is not None and mtr is not None and mtc >= E2_MT - 0.02 and mtc >= mtr - 0.02}
        gc = (ext["gsm_tools_fresh"].get(cand if cand != "h2" else "h2_mean") or {}).get("accuracy")
        gr = (ext["gsm_tools_fresh"].get(ref) or {}).get("accuracy")
        g["11_gsm_tools_fresh_ge_-5"] = {"cand": gc, "ref": gr, "pass": gc is not None and gr is not None and gc >= gr - 0.05}
        GF = ext["general_fresh"]
        gv = lambda su, m: GF.get(su, {}).get(m if m != "h2" else "h2_mean")  # noqa: E731
        ok12 = all(gv(su, cand) is not None and gv(su, ref) is not None and gv(su, cand) >= gv(su, ref) - th
                   for su, th in (("gsm8k", 0.03), ("ifeval", 0.05), ("nq_open", 0.05)))
        g["12_general_fresh"] = {su: [gv(su, cand), gv(su, ref)] for su in ("gsm8k", "ifeval", "nq_open")} | {"pass": ok12}
        g["n_passed"] = sum(v["pass"] for k, v in g.items() if isinstance(v, dict) and "pass" in v)
        g["all_pass"] = g["n_passed"] == 12
        if cand == "h2":
            sl = out["seed_level"]
            g["supported_improvement"] = {
                k: bool(P.get(f"{ref}->h2", {}).get(f"confirm:{m}", {}).get("ci95_pp", [0])[0] > 0 and
                        all(v > 0 for v in sl.get(f"confirm:{m}", {}).get("per_seed_delta_pp", {"x": -1}).values()))
                for k, m in (("1_semantic", "semantic"), ("3_success", "success"))}
            g["seed_stable"] = all(sl.get(f"confirm:{m}", {}).get("same_sign") and sl[f"confirm:{m}"]["sd"] <= 3
                                   for m in ("semantic", "success") if f"confirm:{m}" in sl)
        return g
    for cand, ref in (("h2", "t3s43"), ("h1", "t3s43"), *[(x, "t3s43") for x in SEEDS], ("h3", "s20w")):
        g = gates(cand, ref)
        if g:
            out["gates"][f"{ref}->{cand}"] = g
    out["notes"] = [
        "H2 = per-task mean over seeds 42/43/44; metric summaries 'h2_mean' are means of per-seed metrics (D-063).",
        "E2 BFCL ST holdout (75.21) and BFCL MT odd (3.50) come from the P4-F final window (cross-window references).",
        "s20w / e2 / d020 / base were run on the P4-H sets and fresh externals only; their P4-F / P4-G / BFCL numbers are in earlier reports.",
        "Gate 7's P4-F part is computed on the env format only.",
    ]
    (ROOT / a.out).write_text(json.dumps(out, indent=2, default=str) + "\n")
    for s in ("dev", "confirm", "confirmplain"):
        for m, v in out["sets"][s].items():
            if m == "h2_sd":
                continue
            print(f"{s:12s} {m:7s} succ {v['success']} sem {v['semantic_arg_accuracy']} clar {v['clarification_accuracy']} "
                  f"fab {v['fabricated_id_rate']} unseen {v['unseen_tool_success']} multi {v['multi_step_completion']} "
                  f"prem {v['premature_termination']} notool {v['no_tool_any_call']}")
    print(json.dumps({k: {kk: (vv.get("pass") if isinstance(vv, dict) else vv) for kk, vv in g.items()} for k, g in out["gates"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
