"""Paper 1 / N7-E (D-090): large candidate-set failure analysis of tool DISCRIMINATION (CPU; forced-choice outputs).

  python paper1-post-training/eval/pt_n7e_large_k.py   # -> results/PT_N7E_large_k.json
On N2 eval tool items (2,250 = 450 requests x 5 K) with the N7-B forced choice (NO_CALL impossible), per model:
  accuracy by K; for wrong picks: rank of the chosen tool among distractors by bge-m3 similarity to the gold, gold-chosen cosine,
  request-token Jaccard of chosen vs gold, description length of chosen vs gold, relative positions; and WITHIN-K logistic-free
  contrasts (accuracy by tercile) of: prompt length (context), distractor density (# distractors with cosine >= 0.70 to the gold),
  gold position, gold description length, gold seen in training, ambiguity flag. Within-K contrasts separate these factors
  from K itself; they remain observational (factors co-vary), so they are reported as associations, not causes.
Kimi K3.1: no forced choice exists; its greedy wrong picks on the identical Baseline scale K = 50 / 100 items are compared
with S-conv's using the same similarity-rank measure (N1 method).
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from routing.core import norm_name  # noqa: E402
import pt_n1_failure as N1  # noqa: E402
from pt_n7b_analyze import M, D7, load  # noqa: E402

N2 = ROOT / "data/processed/pt/n2"
PT = ROOT / "data/processed/pt"
BED = Path("/Volumes/kingston/paper/model-serving/bedrock-runtime/results/tool_routing")


def wt(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def terciles(vals, ok):
    q = np.quantile(vals, [1 / 3, 2 / 3])
    b = np.digitize(vals, q)
    return {f"t{j + 1}": {"n": int((b == j).sum()), "acc": round(float(ok[b == j].mean()), 4) if (b == j).any() else None,
                          "range": [round(float(vals[b == j].min()), 3), round(float(vals[b == j].max()), 3)] if (b == j).any() else None} for j in range(3)}


def main() -> int:
    E = N1.emb()
    tx = lambda c: f"{c['name']}: {c['description']}"  # noqa: E731
    ev = {e["id"]: e for e in map(json.loads, open(N2 / "eval.jsonl"))}
    ids = sorted(i for i, e in ev.items() if e["label"] == "tool")
    trained = set()
    for f in [PT / "train_sft.jsonl", PT / "train_grpo.jsonl"] + [PT / "n2" / f"{s}.jsonl" for s in ("train_hn", "train_ctrl", "grpo_pool_hn")]:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                trained.add(norm_name(c["name"]))
    feat = {}
    for i in ids:
        e = ev[i]
        g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
        gv = E.get(tx(g))
        dis = [c for c in e["candidates"] if c["tool_id"] not in e["gold"]]
        cos = {c["tool_id"]: (float(gv @ E[tx(c)]) if gv is not None and tx(c) in E else np.nan) for c in dis}
        feat[i] = {"gold": g, "cos": cos, "density70": int(sum(v >= 0.70 for v in cos.values() if v == v)),
                   "gold_pos": e["candidates"].index(g) / max(1, e["k"] - 1), "gold_desc_len": len(g["description"].split()),
                   "gold_trained": norm_name(g["name"]) in trained, "flag": e["provenance"]["flag_ambiguous"],
                   "req": wt(e["request"]), "mean_desc_len": float(np.mean([len(c["description"].split()) for c in e["candidates"]]))}
    OUT = {"decision": "D-090", "status": "diagnostic; associations within K, not causal", "models": {}}
    for m, (gdev, geval, tag) in M.items():
        fp = D7 / "sealed" / f"t1.{tag}.R_name.eval.jsonl"
        if not fp.exists():
            continue
        f = load(fp)
        g = load(f"{geval}.R_name.eval.jsonl")
        ok = np.array([f[i]["forced"] in ev[i]["gold"] for i in ids])
        K = np.array([ev[i]["k"] for i in ids])
        rec = {"acc_by_K": {f"K{k}": round(float(ok[K == k].mean()), 4) for k in (5, 10, 20, 50, 100)}}
        wr = collections.defaultdict(list)
        for j, i in enumerate(ids):
            if ok[j] or f[i]["forced"] == "INVALID":
                continue
            ch = next(c for c in ev[i]["candidates"] if c["tool_id"] == f[i]["forced"])
            cs = feat[i]["cos"]
            vals = sorted((v for v in cs.values() if v == v), reverse=True)
            cv = cs.get(ch["tool_id"], np.nan)
            k = ev[i]["k"]
            if cv == cv:
                wr[k].append({"rank": vals.index(cv) + 1, "rank_frac": (vals.index(cv) + 1) / len(vals), "cos": cv,
                              "jac_chosen": jac(feat[i]["req"], wt(tx(ch))), "jac_gold": jac(feat[i]["req"], wt(tx(feat[i]["gold"]))),
                              "len_chosen": len(ch["description"].split()), "len_gold": feat[i]["gold_desc_len"],
                              "pos_chosen": ev[i]["candidates"].index(ch) / max(1, k - 1), "chosen_trained": norm_name(ch["name"]) in trained})
        rec["wrong_picks_by_K"] = {f"K{k}": {"n": len(v), "chosen_is_top1_gold_similar": round(np.mean([x["rank"] == 1 for x in v]), 3),
                                             "chosen_in_top5": round(np.mean([x["rank"] <= 5 for x in v]), 3),
                                             "mean_rank_frac": round(np.mean([x["rank_frac"] for x in v]), 3),
                                             "mean_cos_gold_chosen": round(np.mean([x["cos"] for x in v]), 3),
                                             "chosen_more_lexically_similar_to_request_than_gold": round(np.mean([x["jac_chosen"] > x["jac_gold"] for x in v]), 3),
                                             "chosen_desc_longer_than_gold": round(np.mean([x["len_chosen"] > x["len_gold"] for x in v]), 3),
                                             "chosen_pos_first_quarter": round(np.mean([x["pos_chosen"] < .25 for x in v]), 3),
                                             "chosen_pos_last_quarter": round(np.mean([x["pos_chosen"] >= .75 for x in v]), 3),
                                             "chosen_is_trained_name": round(np.mean([x["chosen_trained"] for x in v]), 3)} for k, v in sorted(wr.items()) if v}
        within = {}
        for k in (20, 50, 100):
            jj = np.flatnonzero(K == k)
            okk = ok[jj]
            within[f"K{k}"] = {
                "prompt_tokens": terciles(np.array([g[ids[j]]["n_prompt"] for j in jj], float), okk),
                "distractor_density_cos70": terciles(np.array([feat[ids[j]]["density70"] for j in jj], float) + np.random.default_rng(0).uniform(0, 1e-6, len(jj)), okk),
                "gold_position": terciles(np.array([feat[ids[j]]["gold_pos"] for j in jj], float), okk),
                "gold_desc_len": terciles(np.array([feat[ids[j]]["gold_desc_len"] for j in jj], float), okk),
                "gold_trained": {"yes": round(float(okk[[feat[ids[j]]["gold_trained"] for j in jj]].mean()), 4),
                                 "no": round(float(okk[[not feat[ids[j]]["gold_trained"] for j in jj]].mean()), 4)},
                "flagged": {"yes": round(float(okk[[feat[ids[j]]["flag"] for j in jj]].mean()), 4),
                            "no": round(float(okk[[not feat[ids[j]]["flag"] for j in jj]].mean()), 4)},
                "track": {t: round(float(okk[[ev[ids[j]]["track"] == t for j in jj]].mean()), 4) for t in ("seen_tool", "unseen_tool", "unseen_family")}}
        rec["within_K"] = within
        # same request across K: is a K = 100 error preceded by a correct K = 5 answer? (degradation vs stable failure)
        byreq = collections.defaultdict(dict)
        for j, i in enumerate(ids):
            byreq[ev[i]["provenance"]["pid"]][ev[i]["k"]] = bool(ok[j])
        rs = [v for v in byreq.values() if len(v) == 5]
        rec["request_trajectories"] = {"n": len(rs), "correct_at_all_K": round(np.mean([all(v.values()) for v in rs]), 3),
                                       "wrong_at_all_K": round(np.mean([not any(v.values()) for v in rs]), 3),
                                       "correct_K5_wrong_K100": round(np.mean([v[5] and not v[100] for v in rs]), 3),
                                       "wrong_K5_correct_K100": round(np.mean([(not v[5]) and v[100] for v in rs]), 3)}
        OUT["models"][m] = rec
    # Kimi vs S-conv greedy wrong picks on the identical Baseline scale K = 50 / 100 items (N1 method)
    it = {e["id"]: e for e in map(json.loads, open(N2 / "final_scale_k50_100.jsonl"))}
    kr = {r["id"]: {"pred": r["pred"]} for r in map(json.loads, open(BED / "20261225T180404Z-f9e597/results.jsonl")) if r["ok"]}
    conv = load(ROOT / "results/pt_runs/n4/sealed/final_fscale.sftconv.R_name.confirm.jsonl")
    hn = load(ROOT / "results/pt_runs/n4/sealed/final_fscale.hn248.R_name.confirm.jsonl")
    OUT["kimi_vs_local_scale_K50_100_wrong_picks"] = {nm: {f"K{K}": N1.analyse_errors(nm, rr, {i: e for i, e in it.items() if e["k"] == K}, E) for K in (50, 100)}
                                                      for nm, rr in (("Kimi K3.1", kr), ("S-conv", conv), ("S-HN", hn))}
    (ROOT / "results/PT_N7E_large_k.json").write_text(json.dumps(OUT, indent=1, default=float) + "\n")
    print("wrote results/PT_N7E_large_k.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
