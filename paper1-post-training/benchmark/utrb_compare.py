"""Paper 1 UTRB (D-093): the unified comparison tables from COMPLETE, protocol-identical predictions only (CPU).

  .venv/bin/python paper1-post-training/benchmark/utrb_compare.py -> results/UTRB_comparison.json
Primary table: UTRB-v1 items (568 requests x 5 K = 2,840; 2,105 tool items), R_name prompt, greedy joint routing and
forced choice. A model enters a column only if every item of that column's denominator has a prediction (COMPLETE);
a missing cell stays missing; nothing is filled from another dataset. Derived methods (calibrated single models, combined
routers) use thresholds fitted on N2 dev only (maximising dev joint accuracy). CPU baselines (BM25, keyword) are run now
on the same items with their NO_CALL threshold tuned on N2 dev. Paired request-clustered bootstrap CIs vs original SFT.
Legacy tables (PT-R1 confirm, candidate-scale = Baseline scale track) are reported separately, on their own items.
"""
from __future__ import annotations

import collections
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
JOINT = {"qwen15_base": "n4/sealed/final_eval.n3sft", "sft_orig": "n4/sealed/final_eval.sftconv", "grpo_orig": "n4/sealed/final_eval.grpoconv",
         "sft_ctrl": "n4/sealed/final_eval.ctrl248", "sft_hn": "n4/sealed/final_eval.hn248", "sft_cur": "n4/sealed/final_eval.cur186",
         "sft_hn_merged": "n4g/sealed/final_eval.n4grpo", "grpo_uni": "n4g/sealed/final_eval.uni025", "grpo_dyn": "n4g/sealed/final_eval.dyn050",
         "grpo_anc": "n4g/sealed/final_eval.anc025"}
FORCED = {"qwen15_base": "n7sft", "sft_orig": "sftconv", "sft_ctrl": "ctrl248", "sft_hn": "hn248", "sft_cur": "cur186",
          "sft_hn_merged": "n7grpo", "grpo_uni": "uni025", "grpo_dyn": "dyn050", "grpo_anc": "anc025"}
DEV = {"sft_orig": "n4/n2dev.sftconv", "sft_hn": "n4/n2dev.hn248", "grpo_anc": "n4g/n2dev.anc025"}
B = 4000


def load(path):
    return {r["id"]: r for r in U.rows(RUN / f"{path}.R_name.{'eval' if 'sealed' in path else 'dev'}.jsonl")}


def s1(r):
    pc, pn = r.get("p_call"), r.get("p_nc")
    if pc is None or pn is None:
        return None
    return math.log(max(pc, 1e-12)) - math.log(max(pn, 1e-12))


def auroc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    order = np.argsort(allv)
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
    return {"diff_pp": round(100 * s.sum() / n.sum(), 2), "ci95_pp": [round(100 * float(np.quantile(bs, .025)), 2), round(100 * float(np.quantile(bs, .975)), 2)]}


def fit_tau(dev_rows):
    """threshold on S1 maximising dev joint accuracy when the call decision is replaced by S1 >= tau (greedy tool kept)"""
    sc = sorted({s1(r) for r in dev_rows if s1(r) is not None})
    best = (-1, None)
    for t in [-1e9] + sc:
        ok = 0
        for r in dev_rows:
            call = s1(r) is not None and s1(r) >= t
            ok += (r["label"] == "no_call" and not call) or (r["label"] == "tool" and call and r["outcome"] == "correct_tool")
        if ok > best[0]:
            best = (ok, t)
    return best[1]


def main():
    from routing.baselines import BM25Router, KeywordRouter, tool_text
    from routing.core import NO_CALL, norm_name
    man = json.load(open(BM / "manifests/utrb_v1.json"))
    ann = man["annotations"]
    ids = man["item_ids"]
    items = {e["id"]: e for e in U.rows(U.DATASETS["n2_eval"][0])}
    reg, M, E, grp, is_held, n2i, held_names = U.registry()
    tool = [i for i in ids if ann[i]["label"] == "tool"]
    nc = [i for i in ids if ann[i]["label"] == "no_call"]
    cols = {"overall": ids, "no_call": nc, "correct_tool": tool, "k50": [i for i in ids if ann[i]["k"] == 50],
            "k100": [i for i in ids if ann[i]["k"] == 100], "high_density": [i for i in tool if ann[i]["high_density"]],
            "unseen_tools": [i for i in tool if ann[i]["track"] == "unseen_tool" and not ann[i]["unseen_tool_alias"]],
            "held_out_families": [i for i in tool if ann[i]["track"] == "unseen_family"]}
    # ---- per-model outcome dicts: joint outcome per item, forced correctness per tool item
    J, F, S = {}, {}, {}
    for m, p in JOINT.items():
        rs = load(p)
        J[m] = {i: rs[i] for i in ids}
    for m, a in FORCED.items():
        rs = {r["id"]: r for r in U.rows(RUN / f"n7b/sealed/t1.{a}.R_name.eval.jsonl")}
        F[m] = {i: float(rs[i]["forced_outcome"] == "correct_tool") for i in tool}
    # ---- CPU baselines, run now; NO_CALL threshold tuned on N2 dev only
    regtexts = [tool_text(t) for t in reg]
    dev = U.rows(U.DEV_SETS["n2_dev"])
    for name, r in (("bm25", BM25Router(regtexts)), ("keyword", KeywordRouter())):
        tau = r.tune(dev)
        rows_ = {}
        for i in ids:
            ex = items[i]
            sc = r.scores(ex)
            k = int(np.argmax(sc))
            pred = ex["candidates"][k]["tool_id"] if sc[k] >= tau else NO_CALL
            outc = ("correct_no_call" if pred == NO_CALL else "unnecessary_call") if ex["label"] == "no_call" else \
                   ("missed_call" if pred == NO_CALL else ("correct_tool" if pred in ex["gold"] else "wrong_tool"))
            rows_[i] = {"outcome": outc, "pred": pred, "forced_ok": float(ex["candidates"][k]["tool_id"] in ex["gold"]) if ex["label"] == "tool" else None,
                        "score": sc[k], "label": ex["label"]}
        J[name] = rows_
        F[name] = {i: rows_[i]["forced_ok"] for i in tool}
        S[name] = {"tau_n2dev": tau}
    # ---- calibrated single models and combined routers (dev-fitted thresholds; chooser = forced choice)
    devr = {m: list(load(p).values()) for m, p in DEV.items()}
    derived = {"cal_sft_orig": ("sft_orig", "sft_orig"), "cal_sft_hn": ("sft_hn", "sft_hn"),
               "router_hn_anc": ("sft_hn", "grpo_anc"), "router_hn_sftorig": ("sft_hn", "sft_orig")}
    for name, (det, cho) in derived.items():
        tau = fit_tau(devr[det])
        rows_ = {}
        for i in ids:
            r = J[det][i]
            call = s1(r) is not None and s1(r) >= tau
            if r["label"] == "no_call":
                outc = "unnecessary_call" if call else "correct_no_call"
            else:
                outc = "missed_call" if not call else ("correct_tool" if F[cho][i] else "wrong_tool")
            rows_[i] = {"outcome": outc, "label": r["label"], "p_call": r.get("p_call"), "p_nc": r.get("p_nc")}
        J[name] = rows_
        F[name] = F[cho]
        S[name] = {"detector": det, "chooser": cho, "tau_s1_n2dev": tau, "dev_fit": "max N2-dev joint accuracy (greedy tool on dev)"}
    held_cont = {}
    for m in R.M:
        tr = [t for t in m[5] if t in U.TRAIN]
        g, c = U.tool_sets([p for t in tr for p in U.TRAIN[t]]) if tr else (set(), set())
        held_cont[m[0]] = bool((g | c) & held_names)
    held_cont.update({"bm25": False, "keyword": False})
    for d, (det, cho) in derived.items():
        held_cont[d] = held_cont[det] or held_cont[cho]
    # ---- metrics
    table = {}
    for m, rows_ in J.items():
        y = {i: float(rows_[i]["outcome"] in ("correct_tool", "correct_no_call")) for i in ids}
        ct = {i: float(rows_[i]["outcome"] == "correct_tool") for i in tool}
        called = {i: rows_[i]["outcome"] not in ("correct_no_call", "missed_call", "invalid_output") for i in ids}
        row = {"overall": 100 * np.mean([y[i] for i in ids]), "no_call": 100 * np.mean([y[i] for i in nc]),
               "correct_tool": 100 * np.mean([ct[i] for i in tool]),
               "forced_choice": 100 * np.mean([F[m][i] for i in tool]) if m in F else None,
               "k50": 100 * np.mean([y[i] for i in cols["k50"]]), "k100": 100 * np.mean([y[i] for i in cols["k100"]]),
               "high_density": 100 * np.mean([ct[i] for i in cols["high_density"]]),
               "high_density_forced": 100 * np.mean([F[m][i] for i in cols["high_density"]]) if m in F else None,
               "unseen_tools": 100 * np.mean([ct[i] for i in cols["unseen_tools"]]),
               "held_out_families": 100 * np.mean([ct[i] for i in cols["held_out_families"]]),
               "held_out_families_valid": not held_cont.get(m, True),
               "unnecessary_call": 100 * np.mean([rows_[i]["outcome"] == "unnecessary_call" for i in nc]),
               "missed_call": 100 * np.mean([rows_[i]["outcome"] == "missed_call" for i in tool]),
               "wrong_tool": 100 * np.mean([rows_[i]["outcome"] == "wrong_tool" for i in tool]),
               "invalid": 100 * np.mean([rows_[i]["outcome"] == "invalid_output" for i in ids])}
        ncall = sum(called.values())
        row["call_precision"] = 100 * sum(called[i] for i in tool) / max(1, ncall)
        row["call_recall"] = 100 * sum(called[i] for i in tool) / len(tool)
        sc = {i: s1(rows_[i]) for i in ids} if all("p_call" in rows_[i] for i in ids) else None
        if sc and all(v is not None for v in sc.values()) and m not in derived:
            row["call_auroc_s1"] = auroc([sc[i] for i in tool], [sc[i] for i in nc])
        lat = [rows_[i].get("latency_a") for i in ids if rows_[i].get("latency_a") is not None]
        if lat:
            row["latency_s_p50_p95_p99"] = [round(float(np.quantile(lat, q)), 3) for q in (.5, .95, .99)]
        row = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}
        if m != "sft_orig":
            yr = {i: float(J["sft_orig"][i]["outcome"] in ("correct_tool", "correct_no_call")) for i in ids}
            row["vs_sft_orig_overall"] = paired(y, yr, ids, ann)
            if m in F:
                row["vs_sft_orig_forced"] = paired(F[m], F["sft_orig"], tool, ann)
        table[m] = row
    denoms = {k: len(v) for k, v in cols.items()}
    # ---- legacy tables (identical items within each legacy benchmark; not comparable with the primary table)
    preds = json.load(open(BM / "registry/predictions.json"))["files"]
    legacy = {}
    for ds in ("pt_confirm_r1", "pt_f_scale"):
        its = {e["id"]: e for e in U.rows(U.DATASETS[ds][0])}
        per = {}
        for p in preds:
            if p["dataset"] != ds or p["items_matched"] != len(its) or p["cond"] not in ("R_name", None) or p["model_id"].startswith("non-") \
               or p["protocol"] == "forced_choice" or not p["dataset_sha_verified"]:
                continue
            fp = (U.ROOT.parent.parent / p["file"]) if p["file"].startswith("model-serving") else U.ROOT / p["file"]
            rs = {r["id"]: r for r in U.rows(fp) if r["id"] in its}
            per.setdefault(p["model_id"], rs)
        out = {}
        for m, rs in per.items():
            ys = [float(rs[i]["outcome"] in ("correct_tool", "correct_no_call")) for i in its]
            t_ = [i for i in its if its[i]["label"] == "tool"]
            n_ = [i for i in its if its[i]["label"] == "no_call"]
            out[m] = {"n": len(its), "joint": round(100 * np.mean(ys), 2),
                      "no_call": round(100 * np.mean([rs[i]["outcome"] == "correct_no_call" for i in n_]), 2) if n_ else None,
                      "correct_tool": round(100 * np.mean([rs[i]["outcome"] == "correct_tool" for i in t_]), 2),
                      "by_k": {str(k): round(100 * np.mean([rs[i]["outcome"] in ("correct_tool", "correct_no_call") for i in its if its[i]["k"] == k]), 2)
                               for k in sorted({e["k"] for e in its.values()}) if ds == "pt_f_scale"}}
        legacy[ds] = out
    res = {"decision": "D-093", "benchmark": man["name"], "items": len(ids), "denominators": denoms, "table": table, "derived": S,
           "held_out_family_contaminated_models": sorted(m for m, v in held_cont.items() if v), "legacy": legacy,
           "notes": ["single seed for every model in the primary table", "latency_a: in-window wall time per request at 48 concurrent "
                     "workers; comparable only within one window", "forced choice for BM25 / keyword = argmax score (no threshold)"]}
    (U.ROOT / "results/UTRB_comparison.json").write_text(json.dumps(res, indent=1) + "\n")
    hdr = ["overall", "no_call", "correct_tool", "forced_choice", "k50", "k100", "high_density", "unseen_tools", "held_out_families"]
    print("denominators", denoms)
    for m, r in table.items():
        print(f"{m:18s}", " ".join(f"{(r[h] if r[h] is not None else float('nan')):6.1f}" for h in hdr), "" if r["held_out_families_valid"] else "(held-out family: contaminated)",
              r.get("call_auroc_s1"), r.get("vs_sft_orig_overall"))
    for ds, t in legacy.items():
        print("legacy", ds, {m: (v["joint"], v["no_call"], v["correct_tool"]) for m, v in t.items()})


if __name__ == "__main__":
    main()
