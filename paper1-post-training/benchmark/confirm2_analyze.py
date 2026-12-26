"""Paper 1 final confirmation (D-095): the registered confirm2 analysis. Runs only after every frozen output exists.

  .venv/bin/python paper1-post-training/benchmark/confirm2_analyze.py -> results/PT_confirm2_analysis.json
Requires results/PT_confirm2_freeze.json (written BEFORE any confirm2 output). Verifies that this file's sha256 equals the
frozen analysis-code hash, that every frozen method has complete outputs, and that each sealed output matches the sha256
recorded at collection. Nothing is tuned here: calibration thresholds and CPU-router thresholds are copied from the freeze.
PRIMARY: joint routing accuracy on the eligible items (609 requests x 5 K = 3,045; p034485 excluded), five contrasts, Holm.
SECONDARY (descriptive): forced choice (local models), K, NO_CALL, tool tracks, high density, held-out family (validity per
model; 8 requests), all-610 sensitivity. Paired request-clustered bootstrap (10,000 resamples, seed 95001).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402

ROOT = U.ROOT
FREEZE = ROOT / "results/PT_confirm2_freeze.json"
B, SEED = 10000, 95001


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def s1(r):
    pc, pn = r.get("p_call"), r.get("p_nc")
    if pc is None or pn is None:
        return None
    return math.log(max(pc, 1e-12)) - math.log(max(pn, 1e-12))


def paired(ya, yb, ids, pid):
    cl = collections.defaultdict(list)
    for i in ids:
        cl[pid[i]].append(ya[i] - yb[i])
    keys = sorted(cl)
    s = np.array([sum(cl[k]) for k in keys])
    n = np.array([len(cl[k]) for k in keys])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    d = float(s.sum() / n.sum())
    p_two = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"diff_pp": round(100 * d, 2), "ci95_pp": [round(100 * float(np.quantile(bs, .025)), 2), round(100 * float(np.quantile(bs, .975)), 2)],
            "p_boot_two_sided": round(p_two, 5), "items": int(n.sum()), "clusters": len(keys)}


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej, m = [False] * len(ps), len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def main():
    fr = json.loads(FREEZE.read_text())
    assert sha(__file__) == fr["analysis_code_sha256"]["paper1-post-training/benchmark/confirm2_analyze.py"], "analysis code changed after the freeze"
    items = {e["id"]: e for e in U.rows(ROOT / fr["dataset"]["path"])}
    assert sha(ROOT / fr["dataset"]["path"]) == fr["dataset"]["sha256"]
    excl = set(fr["exclusions"]["pids"])
    pid = {i: U.pid(e) for i, e in items.items()}
    elig = [i for i in items if pid[i] not in excl]
    allids = list(items)
    tool_e = [i for i in elig if items[i]["label"] == "tool"]
    for reg_p in fr["sealed_registries"]:
        rp = ROOT / reg_p
        if rp.exists():
            for name, v in json.loads(rp.read_text()).items():
                f = rp.parent / name
                if f.exists():
                    assert sha(f) == v["sha256"], f"sealed output differs from its collection hash: {name}"
    J, F, missing = {}, {}, []
    for m, spec in fr["methods"].items():
        if spec["kind"] in ("local", "shared7b", "cpu"):
            p = ROOT / spec["output"]
            if not p.exists():
                missing.append(m)
                continue
            rs = {r["id"]: r for r in U.rows(p)}
            if not set(allids) <= set(rs):
                missing.append(m)
                continue
            J[m] = rs
            if spec.get("forced", False):
                F[m] = {i: float((rs[i].get("forced") in items[i]["gold"]) if "forced" in rs[i] else rs[i].get("forced_outcome") == "correct_tool")
                        for i in allids if items[i]["label"] == "tool"}
        elif spec["kind"] == "kimi":
            runs = [d for d in U.BEDROCK.glob("*/manifest.json") if json.loads(d.read_text()).get("split") == "confirm2"]
            if not runs:
                missing.append(m)
                continue
            rs = {r["id"]: dict(r, outcome="invalid_output" if r["outcome"] == "api_failure" else r["outcome"])
                  for r in U.rows(runs[0].parent / "results.jsonl")}
            if not set(allids) <= set(rs):
                missing.append(m)
                continue
            J[m] = rs
    for m, spec in fr["methods"].items():
        if spec["kind"] == "derived":
            det, cho, tau = spec["detector"], spec["chooser"], spec["tau_s1_n2dev"]
            if det not in J or cho not in F:
                missing.append(m)
                continue
            rows_ = {}
            for i in allids:
                r = J[det][i]
                call = s1(r) is not None and s1(r) >= tau
                outc = ("unnecessary_call" if call else "correct_no_call") if items[i]["label"] == "no_call" else \
                       ("missed_call" if not call else ("correct_tool" if F[cho][i] else "wrong_tool"))
                rows_[i] = {"outcome": outc}
            J[m] = rows_
            F[m] = F[cho]
    assert not missing, f"frozen methods without complete outputs: {missing}"
    y = {m: {i: float(J[m][i]["outcome"] in ("correct_tool", "correct_no_call")) for i in allids} for m in J}
    ann = {}
    reg, M, E, grp, is_held, n2i, held_names = U.registry()
    from routing.core import norm_name
    for i, e in items.items():
        g = U.gold_tool(e)
        ann[i] = {"k": e["k"], "track": e["track"], "label": e["label"], "density70": U.density70(e) if g else None,
                  "held": bool(g is not None and norm_name(g["name"]) in held_names)}
    cuts = {K: float(np.quantile([ann[i]["density70"] for i in tool_e if ann[i]["k"] == K and ann[i]["density70"] is not None], 2 / 3)) for K in (5, 10, 20, 50, 100)}
    sub = {"overall": elig, "no_call": [i for i in elig if ann[i]["label"] == "no_call"], "tool": tool_e,
           **{f"k{K}": [i for i in elig if ann[i]["k"] == K] for K in (5, 10, 20, 50, 100)},
           "seen_tools": [i for i in tool_e if ann[i]["track"] == "seen_tool"], "unseen_tools": [i for i in tool_e if ann[i]["track"] == "unseen_tool"],
           "held_out_families": [i for i in tool_e if ann[i]["track"] == "unseen_family"],
           "high_density": [i for i in tool_e if ann[i]["density70"] is not None and ann[i]["density70"] > cuts[ann[i]["k"]]]}
    mean = lambda v: round(100 * float(np.mean(v)), 2) if v else None  # noqa: E731
    table, forced = {}, {}
    for m in J:
        ct = {i: float(J[m][i]["outcome"] == "correct_tool") for i in tool_e}
        r = {"overall": mean([y[m][i] for i in elig]), "no_call": mean([y[m][i] for i in sub["no_call"]]), "correct_tool": mean([ct[i] for i in tool_e]),
             "unnecessary_call": mean([J[m][i]["outcome"] == "unnecessary_call" for i in sub["no_call"]]),
             "missed_call": mean([J[m][i]["outcome"] == "missed_call" for i in tool_e]), "wrong_tool": mean([J[m][i]["outcome"] == "wrong_tool" for i in tool_e]),
             "invalid": mean([J[m][i]["outcome"] == "invalid_output" for i in elig]), "overall_all610": mean([y[m][i] for i in allids])}
        for K in (5, 10, 20, 50, 100):
            r[f"k{K}"] = mean([y[m][i] for i in sub[f"k{K}"]])
        for c in ("seen_tools", "unseen_tools", "held_out_families", "high_density"):
            r[c] = mean([ct[i] for i in sub[c]])
        r["held_out_families_valid"] = fr["methods"][m].get("held_out_family_valid")
        if all(s1(J[m][i]) is not None for i in elig) and fr["methods"][m]["kind"] in ("local", "shared7b"):
            from utrb_compare import auroc
            r["call_auroc_s1"] = round(auroc([s1(J[m][i]) for i in tool_e], [s1(J[m][i]) for i in sub["no_call"]]), 3)
        table[m] = r
        if m in F:
            f = F[m]
            forced[m] = {"forced_choice": mean([f[i] for i in tool_e]), **{f"k{K}": mean([f[i] for i in tool_e if ann[i]["k"] == K]) for K in (5, 10, 20, 50, 100)},
                         "high_density": mean([f[i] for i in sub["high_density"]]), "unseen_tools": mean([f[i] for i in sub["unseen_tools"]])}
    prim = []
    for c in fr["primary_contrasts"]:
        a, b = c["a"], c["b"]
        r = paired(y[a], y[b], elig, pid)
        r_all = paired(y[a], y[b], allids, pid)
        prim.append({**c, **r, "sensitivity_all_610": r_all})
    rej = holm([p["p_boot_two_sided"] for p in prim])
    for p, rj in zip(prim, rej):
        p["holm_reject_at_0.05"] = rj
    sec = {}
    for m in F:
        if m != "sft_orig" and "sft_orig" in F:
            sec[f"forced:{m}-sft_orig"] = paired(F[m], F["sft_orig"], tool_e, pid)
    seeds = {}
    for g, ms in fr["seed_groups"].items():
        for k in ("overall", "no_call", "correct_tool", "k100"):
            v = [table[m][k] for m in ms]
            seeds.setdefault(g, {})[k] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2), "seeds": dict(zip(ms, v))}
        if all(m in forced for m in ms):
            v = [forced[m]["forced_choice"] for m in ms]
            seeds[g]["forced_choice"] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2), "seeds": dict(zip(ms, v))}
    res = {"decision": "D-095", "freeze_sha256": sha(FREEZE), "eligible_items": len(elig), "eligible_requests": len({pid[i] for i in elig}),
           "denominators": {k: len(v) for k, v in sub.items()}, "high_density_cut_by_k": cuts, "primary": prim, "joint": table, "forced": forced,
           "secondary_forced_vs_sft_orig": sec, "multi_seed": seeds}
    (ROOT / "results/PT_confirm2_analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for p in prim:
        print(p["name"], p["diff_pp"], p["ci95_pp"], p["p_boot_two_sided"], "Holm reject" if p["holm_reject_at_0.05"] else "not rejected")
    for m, r in sorted(table.items(), key=lambda kv: -kv[1]["overall"]):
        print(f"{m:20s} {r['overall']:6.1f} {r['no_call']:6.1f} {r['correct_tool']:6.1f}", forced.get(m, {}).get("forced_choice"))


if __name__ == "__main__":
    main()
