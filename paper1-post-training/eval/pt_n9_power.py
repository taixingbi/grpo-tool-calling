"""Paper 1 / N9-G (D-092): power of the registered N9 comparisons, from existing paired forced-choice outputs (CPU).

  .venv/bin/python paper1-post-training/eval/pt_n9_power.py   -> results/PT_N9_power.json
Proxy: N7-B forced-choice outputs on the (already inspected) N2 eval split, tool items at K = 50 and 100 (the same
requests at both K: 2 items per request, as in the N9 primary subset). Pairs of SFT recipes on related data are the
proxy for E2 vs E1 / E1w. The per-request paired difference d_r = mean over its items of (y_A - y_B);
SE(n) = sd(d_r) / sqrt(n); MDE(80% power, two-sided alpha .05) = 2.80 * SE. Also: the high-density tercile
(distractors with cosine >= 0.70 to the gold, N7-E), a gold-cluster design effect 1 + (m - 1) rho for m = 396 / #golds,
and the one-sided fixed-sequence second test (E2 vs E1w) at the same alpha. No N9 data or outputs are used.
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-post-training/data"))
RUN = ROOT / "results/pt_runs/n7b/sealed"
PAIRS = [("sftconv", "hn248"), ("sftconv", "ctrl248"), ("hn248", "ctrl248"), ("hn248", "cur186"), ("ctrl248", "cur186"), ("n7grpo", "uni025")]


def main():
    from pt_n9_build import load_registry
    reg, M = load_registry()
    E = {(t["name"], t["description"]): M[i] for i, t in enumerate(reg)}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/pt/n2/eval.jsonl")}
    dens = {}
    for i, e in items.items():
        if e["label"] != "tool":
            continue
        g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
        gv = E.get((g["name"], g["description"]))
        if gv is None:
            continue
        dens[i] = sum(float(gv @ E[(c["name"], c["description"])]) >= 0.70 for c in e["candidates"]
                      if c["tool_id"] not in e["gold"] and (c["name"], c["description"]) in E)
    y = {}
    for m in {x for p in PAIRS for x in p}:
        f = RUN / f"t1.{m}.R_name.eval.jsonl"
        y[m] = {r["id"]: float(r["forced_outcome"] == "correct_tool") for r in map(json.loads, open(f))}
    big = [i for i in dens if items[i]["k"] in (50, 100)]
    cut = np.quantile([dens[i] for i in big], 2 / 3)
    subsets = {"k50_100_all": big, "k50_100_high_density_tercile": [i for i in big if dens[i] > cut]}
    n9 = json.load(open(ROOT / "data/manifests/derived/pt_n9.json"))
    n_diag = n9["files"]["diag.jsonl"]["requests"]
    golds = len({json.loads(l)["gold_name"] for l in open(ROOT / "data/processed/pt/n9/diag.jsonl")})
    m_per_gold = n_diag / golds
    res = {"decision": "D-092", "proxy": "N7-B forced choice on N2 eval (inspected), K = 50 / 100", "n9_primary_requests": n_diag,
           "n9_diag_distinct_golds": golds, "requests_per_gold": round(m_per_gold, 2), "density_tercile_cut": float(cut), "pairs": {}}
    worst = 0
    for name, ids in subsets.items():
        for a_, b_ in PAIRS:
            per = collections.defaultdict(list)
            for i in ids:
                if i in y[a_] and i in y[b_]:
                    per[items[i]["provenance"]["pid"]].append(y[a_][i] - y[b_][i])
            d = np.array([np.mean(v) for v in per.values()])
            sd = float(d.std(ddof=1))
            se = sd / math.sqrt(n_diag)
            out = {"proxy_requests": len(d), "proxy_items": int(sum(map(len, per.values()))),
                   "acc_a": round(float(np.mean([y[a_][i] for i in ids if i in y[a_]])), 4),
                   "acc_b": round(float(np.mean([y[b_][i] for i in ids if i in y[b_]])), 4),
                   "discordant_item_rate": round(float(np.mean([abs(x) for v in per.values() for x in v])), 4),
                   "sd_request_diff": round(sd, 4), "se_pp_at_n9": round(100 * se, 2), "mde80_pp": round(100 * 2.80 * se, 2)}
            for rho in (0.1, 0.3):
                de = 1 + (m_per_gold - 1) * rho
                out[f"mde80_pp_gold_rho{rho}"] = round(100 * 2.80 * se * math.sqrt(de), 2)
            res["pairs"][f"{name}:{a_}-{b_}"] = out
            if name.endswith("tercile") and a_ != "n7grpo":
                worst = max(worst, out["mde80_pp"])
    res["worst_sft_pair_mde80_pp_high_density"] = worst
    res["note"] = ("N9 diag high-density items are harder than the N2-eval high tercile (24 near-duplicates at K = 100), so the "
                   "discordance and the MDE may be larger; the registered +3 pp threshold is checked against these MDEs")
    (ROOT / "results/PT_N9_power.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
