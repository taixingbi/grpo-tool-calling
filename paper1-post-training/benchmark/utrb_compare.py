"""Paper 1 UTRB (D-093 / D-094): the unified comparison on UTRB-v1 from COMPLETE, protocol-identical predictions (CPU).

  .venv/bin/python paper1-post-training/benchmark/utrb_compare.py -> results/UTRB_comparison.json
Joint-routing table and a SEPARATE forced-choice table on the identical UTRB-v1 items (2,840; 2,105 tool items).
A model enters a table only if every item of the denominator has a prediction; nothing is filled from other datasets.
Sources: N3 / N4 / N7-B stored rows, the D-094 window (results/pt_runs/utrb), the shared 7B run (results/pt_runs/utrb7b),
Kimi K3.1 (bedrock-runtime run on split utrb_v1), CPU routers (results/pt_runs/utrb_cpu). Calibrated single models and
combined routers are derived with thresholds fitted on N2 dev only. Paired request-clustered bootstrap CIs.
API failures (Kimi) count as invalid outputs (end-to-end accuracy).
"""
from __future__ import annotations

import collections
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402
import utrb_registry as R  # noqa: E402

BM = Path(__file__).resolve().parent
RUN = U.ROOT / "results/pt_runs"
B = 4000
JOINT = {"qwen15_base": "n4/sealed/final_eval.n3sft.R_name.eval", "sft_orig": "n4/sealed/final_eval.sftconv.R_name.eval",
         "grpo_orig": "n4/sealed/final_eval.grpoconv.R_name.eval", "sft_ctrl": "n4/sealed/final_eval.ctrl248.R_name.eval",
         "sft_hn": "n4/sealed/final_eval.hn248.R_name.eval", "sft_cur": "n4/sealed/final_eval.cur186.R_name.eval",
         "sft_hn_merged": "n4g/sealed/final_eval.n4grpo.R_name.eval", "grpo_uni": "n4g/sealed/final_eval.uni025.R_name.eval",
         "grpo_dyn": "n4g/sealed/final_eval.dyn050.R_name.eval", "grpo_anc": "n4g/sealed/final_eval.anc025.R_name.eval",
         "sft_orig_s43": "utrb/sealed/utrb.s43_500.R_name.eval", "sft_orig_s44": "utrb/sealed/utrb.s44_500.R_name.eval",
         "grpo_orig_s43": "utrb/sealed/utrb.g43_150.R_name.eval", "grpo_orig_s44": "utrb/sealed/utrb.g44_150.R_name.eval",
         "grpo_extended": "utrb/sealed/utrb.gC300.R_name.eval", "sft_then_grpo": "utrb/sealed/utrb.gD050.R_name.eval",
         "grpo_filtered": "utrb/sealed/utrb.gD2050.R_name.eval", "qwen7b_base": "utrb7b/sealed/utrb7b.Qwen2.5-7B-Instruct.R_name.eval"}
FORCED_ONLY = {"qwen15_base": "n7b/sealed/t1.n7sft.R_name.eval", "sft_orig": "n7b/sealed/t1.sftconv.R_name.eval",
               "sft_ctrl": "n7b/sealed/t1.ctrl248.R_name.eval", "sft_hn": "n7b/sealed/t1.hn248.R_name.eval",
               "sft_cur": "n7b/sealed/t1.cur186.R_name.eval", "sft_hn_merged": "n7b/sealed/t1.n7grpo.R_name.eval",
               "grpo_uni": "n7b/sealed/t1.uni025.R_name.eval", "grpo_dyn": "n7b/sealed/t1.dyn050.R_name.eval",
               "grpo_anc": "n7b/sealed/t1.anc025.R_name.eval", "grpo_orig": "utrb/sealed/utrbf.gC150.R_name.eval"}
CPU = ["random_uniform", "random_prior", "keyword", "bm25", "embedding", "supervised_lr", "supervised_lr_emb"]
CPU_ID = {"embedding": "bge_m3"}
DEV = {"sft_orig": "n4/n2dev.sftconv.R_name.dev", "sft_hn": "n4/n2dev.hn248.R_name.dev", "grpo_anc": "n4g/n2dev.anc025.R_name.dev"}
SEEDS = {"sft_orig (3 seeds)": ["sft_orig", "sft_orig_s43", "sft_orig_s44"], "grpo_orig (3 seeds)": ["grpo_orig", "grpo_orig_s43", "grpo_orig_s44"]}
SMALL = ["qwen15_base", "sft_orig", "sft_orig_s43", "sft_orig_s44", "grpo_orig", "grpo_orig_s43", "grpo_orig_s44", "sft_then_grpo", "grpo_filtered",
         "grpo_extended", "sft_ctrl", "sft_hn", "sft_hn_merged", "sft_cur", "grpo_uni", "grpo_dyn", "grpo_anc", "cal_sft_orig", "cal_sft_hn",
         "router_hn_anc", "router_hn_sftorig"]


def s1(r):
    pc, pn = r.get("p_call"), r.get("p_nc")
    if pc is None or pn is None:
        return None
    return math.log(max(pc, 1e-12)) - math.log(max(pn, 1e-12))


def auroc(pos, neg):
    allv = np.concatenate([np.array(pos), np.array(neg)])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def paired(ya, yb, ids, ann):
    cl = collections.defaultdict(list)
    for i in ids:
        if i in ya and i in yb:
            cl[ann[i]["pid"]].append(ya[i] - yb[i])
    keys = sorted(cl)
    s = np.array([sum(cl[k]) for k in keys])
    n = np.array([len(cl[k]) for k in keys])
    rng = np.random.default_rng(93001)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return {"diff_pp": round(100 * float(s.sum() / n.sum()), 2), "ci95_pp": [round(100 * float(np.quantile(bs, .025)), 2), round(100 * float(np.quantile(bs, .975)), 2)],
            "items": int(n.sum()), "clusters": len(keys)}


def fit_tau(dev_rows):
    sc = sorted({s1(r) for r in dev_rows if s1(r) is not None})
    best = (-1, None)
    for t in [-1e9] + sc:
        ok = sum((r["label"] == "no_call" and not (s1(r) is not None and s1(r) >= t)) or
                 (r["label"] == "tool" and s1(r) is not None and s1(r) >= t and r["outcome"] == "correct_tool") for r in dev_rows)
        if ok > best[0]:
            best = (ok, t)
    return best[1]


def kimi_rows():
    for d in sorted(glob.glob(str(U.BEDROCK / "*/manifest.json"))):
        m = json.load(open(d))
        if m.get("split") == "utrb_v1":
            rs = U.rows(Path(d).parent / "results.jsonl")
            return {r["id"]: dict(r, outcome="invalid_output" if r["outcome"] == "api_failure" else r["outcome"]) for r in rs}, Path(d).parent.name
    return {}, None


def main():
    man = json.load(open(BM / "manifests/utrb_v1.json"))
    ann = man["annotations"]
    sup = json.load(open(BM / "manifests/utrb_v1_supplementary.json"))["items"]
    ids = man["item_ids"]
    items = {e["id"]: e for e in U.rows(U.DATASETS["n2_eval"][0])}
    tool = [i for i in ids if ann[i]["label"] == "tool"]
    nc = [i for i in ids if ann[i]["label"] == "no_call"]
    _, _, _, _, _, _, held_names = U.registry()
    J, F, notes = {}, {}, {}
    for m, p in JOINT.items():
        f = RUN / f"{p}.jsonl"
        if not f.exists():
            notes[m] = f"joint rows absent: {p}"
            continue
        rs = {r["id"]: r for r in U.rows(f)}
        if not set(ids) <= set(rs):
            notes[m] = f"incomplete joint rows ({len(set(ids) & set(rs))} / {len(ids)})"
            continue
        J[m] = {i: rs[i] for i in ids}
        if all("forced" in rs[i] for i in tool):
            F[m] = {i: float(rs[i]["forced"] in items[i]["gold"]) for i in tool}
    for m, p in FORCED_ONLY.items():
        f = RUN / f"{p}.jsonl"
        if f.exists():
            rs = {r["id"]: r for r in U.rows(f)}
            if set(tool) <= set(rs):
                F[m] = {i: float(rs[i]["forced_outcome"] == "correct_tool") for i in tool}
    cpu_meta = {}
    for c in CPU:
        f = RUN / f"utrb_cpu/{c}.jsonl"
        if f.exists():
            rs = {r["id"]: r for r in U.rows(f)}
            mid = CPU_ID.get(c, c)
            J[mid] = {i: rs[i] for i in ids}
            F[mid] = {i: float(rs[i]["forced_outcome"] == "correct_tool") for i in tool}
            cpu_meta[mid] = json.load(open(RUN / f"utrb_cpu/{c}.meta.json"))
    kr, krun = kimi_rows()
    if kr and set(ids) <= set(kr):
        J["kimi_k31"] = {i: kr[i] for i in ids}
    elif kr:
        notes["kimi_k31"] = f"incomplete ({len(set(ids) & set(kr))} / {len(ids)})"
    derived = {"cal_sft_orig": ("sft_orig", "sft_orig"), "cal_sft_hn": ("sft_hn", "sft_hn"),
               "router_hn_anc": ("sft_hn", "grpo_anc"), "router_hn_sftorig": ("sft_hn", "sft_orig")}
    dmeta = {}
    for name, (det, cho) in derived.items():
        tau = fit_tau(U.rows(RUN / f"{DEV[det]}.jsonl"))
        rows_ = {}
        for i in ids:
            r = J[det][i]
            call = s1(r) is not None and s1(r) >= tau
            outc = ("unnecessary_call" if call else "correct_no_call") if r["label"] == "no_call" else \
                   ("missed_call" if not call else ("correct_tool" if F[cho][i] else "wrong_tool"))
            rows_[i] = {"outcome": outc, "label": r["label"]}
        J[name] = rows_
        F[name] = F[cho]
        dmeta[name] = {"detector": det, "chooser": cho, "tau_s1_n2dev": tau}
    held_cont = {}
    for m in R.M:
        tr = [t for t in m[5] if t in U.TRAIN]
        g, c = U.tool_sets([p for t in tr for p in U.TRAIN[t]]) if tr else (set(), set())
        held_cont[m[0]] = bool((g | c) & held_names)
    for d, (det, cho) in derived.items():
        held_cont[d] = held_cont[det] or held_cont[cho]
    cols = {"overall": ids, "no_call": nc, "tool": tool, **{f"k{K}": [i for i in ids if ann[i]["k"] == K] for K in (5, 10, 20, 50, 100)},
            "seen_tools": [i for i in tool if ann[i]["track"] == "seen_tool"],
            "unseen_tools": [i for i in tool if ann[i]["track"] == "unseen_tool" and not ann[i]["unseen_tool_alias"]],
            "held_out_families": [i for i in tool if ann[i]["track"] == "unseen_family"],
            "high_density": [i for i in tool if ann[i]["high_density"]],
            "unambiguous_high_density": [i for i in tool if sup[i]["unambiguous_high_density"]]}
    mean = lambda v: round(100 * float(np.mean(v)), 2)  # noqa: E731
    joint, forced = {}, {}
    for m, rows_ in J.items():
        y = {i: float(rows_[i]["outcome"] in ("correct_tool", "correct_no_call")) for i in ids}
        ct = {i: float(rows_[i]["outcome"] == "correct_tool") for i in tool}
        called = {i: rows_[i]["outcome"] in ("correct_tool", "wrong_tool", "unnecessary_call") for i in ids}
        r = {"overall": mean([y[i] for i in ids]), "no_call": mean([y[i] for i in nc]), "correct_tool": mean([ct[i] for i in tool]),
             "unnecessary_call": mean([rows_[i]["outcome"] == "unnecessary_call" for i in nc]),
             "missed_call": mean([rows_[i]["outcome"] == "missed_call" for i in tool]),
             "wrong_tool": mean([rows_[i]["outcome"] == "wrong_tool" for i in tool]),
             "invalid": mean([rows_[i]["outcome"] == "invalid_output" for i in ids]),
             "call_precision": round(100 * sum(called[i] for i in tool) / max(1, sum(called.values())), 2),
             "call_recall": round(100 * sum(called[i] for i in tool) / len(tool), 2)}
        for K in (5, 10, 20, 50, 100):
            r[f"k{K}"] = mean([y[i] for i in cols[f"k{K}"]])
        for c in ("seen_tools", "unseen_tools", "held_out_families", "high_density", "unambiguous_high_density"):
            r[c] = mean([ct[i] for i in cols[c]])
        r["held_out_families_valid"] = not held_cont.get(m, True)
        if m not in derived and all(s1(rows_[i]) is not None for i in ids):
            r["call_auroc_s1"] = round(auroc([s1(rows_[i]) for i in tool], [s1(rows_[i]) for i in nc]), 3)
        if m != "sft_orig":
            yr = {i: float(J["sft_orig"][i]["outcome"] in ("correct_tool", "correct_no_call")) for i in ids}
            r["vs_sft_orig_overall"] = paired(y, yr, ids, ann)
        joint[m] = r
    for m, f in F.items():
        r = {"forced_choice": mean([f[i] for i in tool])}
        for K in (5, 10, 20, 50, 100):
            r[f"k{K}"] = mean([f[i] for i in tool if ann[i]["k"] == K])
        for c in ("seen_tools", "unseen_tools", "held_out_families", "high_density", "unambiguous_high_density"):
            r[c] = mean([f[i] for i in cols[c]])
        if m != "sft_orig":
            r["vs_sft_orig"] = paired(f, F["sft_orig"], tool, ann)
        forced[m] = r
    # multi-seed
    seeds = {}
    for g, ms in SEEDS.items():
        if all(m in joint for m in ms):
            seeds[g] = {}
            for k in ("overall", "no_call", "correct_tool", "k50", "k100", "high_density", "unambiguous_high_density"):
                v = [joint[m][k] for m in ms]
                seeds[g][f"joint_{k}"] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2), "seeds": dict(zip(ms, v))}
            if all(m in forced for m in ms):
                v = [forced[m]["forced_choice"] for m in ms]
                seeds[g]["forced_choice"] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2), "seeds": dict(zip(ms, v))}
    # RQ3 / RQ6: small vs 7B vs Kimi on identical items
    rq = {}
    uh = cols["unambiguous_high_density"]
    small_avail = [m for m in SMALL if m in J]
    best_small_uhd = max(small_avail, key=lambda m: joint[m]["unambiguous_high_density"])
    best_small_overall = max(small_avail, key=lambda m: joint[m]["overall"])
    ctool = lambda m: {i: float(J[m][i]["outcome"] == "correct_tool") for i in tool}  # noqa: E731
    yall = lambda m: {i: float(J[m][i]["outcome"] in ("correct_tool", "correct_no_call")) for i in ids}  # noqa: E731
    for big in ("qwen7b_base", "kimi_k31"):
        if big not in J:
            continue
        rq[big] = {"vs_best_small_overall": {"small": best_small_overall, **paired(yall(big), yall(best_small_overall), ids, ann)},
                   "unambiguous_high_density_joint_correct_tool": {"small": best_small_uhd, **paired(ctool(big), ctool(best_small_uhd), uh, ann)},
                   "high_density_joint_correct_tool": {"small": best_small_uhd, **paired(ctool(big), ctool(best_small_uhd), cols["high_density"], ann)},
                   "vs_sft_orig_unambiguous_high_density": paired(ctool(big), ctool("sft_orig"), uh, ann)}
        fbest = max([m for m in SMALL if m in F], key=lambda m: forced[m]["unambiguous_high_density"])
        rq[big]["unambiguous_high_density_big_joint_vs_best_small_forced"] = {
            "small": fbest, "note": "conservative: the small model's forced choice (no missed calls) vs the large model's joint correct-tool",
            **paired(ctool(big), F[fbest], uh, ann)}
        rq[big]["high_density_big_joint_vs_best_small_forced"] = {"small": fbest, **paired(ctool(big), F[fbest], cols["high_density"], ann)}
        if big in F:
            fb = max([m for m in SMALL if m in F], key=lambda m: forced[m]["unambiguous_high_density"])
            rq[big]["unambiguous_high_density_forced"] = {"small": fb, **paired(F[big], F[fb], uh, ann)}
    # density association within K on unambiguous items (RQ6), every model with forced choice
    dens = {}
    for m, f in F.items():
        out = {}
        for sub, keep in (("all", lambda i: True), ("unambiguous", lambda i: not ann[i]["flag_ambiguous"] and not sup[i]["lexically_ambiguous"])):
            d, w = [], []
            for K in (5, 10, 20, 50, 100):
                ii = [i for i in tool if ann[i]["k"] == K and keep(i)]
                dv = np.array([ann[i]["density70"] for i in ii], float)
                lo_c, hi_c = np.quantile(dv, 1 / 3), np.quantile(dv, 2 / 3)
                lo = [f[i] for i in ii if ann[i]["density70"] <= lo_c]
                hi = [f[i] for i in ii if ann[i]["density70"] > hi_c]
                if lo and hi:
                    d.append(np.mean(hi) - np.mean(lo))
                    w.append(len(ii))
            out[sub] = round(100 * float(np.average(d, weights=w)), 1) if d else None
        dens[m] = out
    res = {"decision": "D-094", "benchmark": man["name"], "items": len(ids), "denominators": {k: len(v) for k, v in cols.items()},
           "joint": joint, "forced": forced, "multi_seed": seeds, "rq_small_vs_large": rq, "forced_density_association_within_k_pp": dens,
           "derived": dmeta, "cpu_baselines": cpu_meta, "kimi_run": krun, "not_included": notes,
           "held_out_family_contaminated_models": sorted(m for m, v in held_cont.items() if v and m in joint),
           "unsupported_cells": {"kimi_k31": "forced choice (no constrained decoding on Bedrock); call AUROC (no log-probs)",
                                 "cpu routers": "call AUROC not computed (scores are not call probabilities)",
                                 "p1e_hybrid": "components (1.5B native + NO_CALL prompt, 7B P1-E routing prompt) not available on UTRB-v1",
                                 "n9_*": "NOT TRAINED"}}
    (U.ROOT / "results/UTRB_comparison.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    hdr = ["overall", "no_call", "correct_tool", "k5", "k100", "high_density", "unambiguous_high_density"]
    for m, r in sorted(joint.items(), key=lambda kv: -kv[1]["overall"]):
        print(f"{m:20s}", " ".join(f"{r[h]:6.1f}" for h in hdr), f"forced {forced[m]['forced_choice']:.1f}" if m in forced else "")
    print(json.dumps({"seeds": seeds, "rq": rq, "notes": notes}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
