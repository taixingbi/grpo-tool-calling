"""Paper 1 UTRB (D-093): automated label-quality analysis of the density-ambiguity confound (CPU; no annotation).

  .venv/bin/python paper1-post-training/benchmark/utrb_quality.py -> results/UTRB_quality.json,
      data/processed/pt/utrb/human_validation_packet.jsonl (gitignored; deferred) + paper1-post-training/benchmark/manifests/human_validation_packet.json
For each near-duplicate (ND) distractor d of an item with gold g (N9 diag: the builder's ND set; UTRB-v1: distractors at
cosine >= 0.70), using only the request and the tool names / descriptions:
  functionally_distinct   rule-based relation tag (pt_n9_relations) is a functional tag (not `unclassified`)
  request_evidence        the request shares >= 1 content token with g but not d (stemmed, stop-words removed)
  request_favours_d       the request shares more content tokens with d-only than with g-only
  bm25_tie_or_win         d's BM25 score for the request >= g's (multiple tools could plausibly satisfy the request)
  description_supports    g ranks first by BM25 among all candidates
Item-level proxies: `lexically_ambiguous` = some ND has no request evidence for g AND bm25_tie_or_win; `contradicting` =
some ND is favoured by the request. Original labels and flags are preserved; nothing is relabelled.
Error association on unflagged items uses EXISTING UTRB-v1 forced-choice predictions (N9 diag has no predictions).
"""
from __future__ import annotations

import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402

BM = Path(__file__).resolve().parent


def main():
    from pt_n9_relations import FUNCTIONAL, relation, stem, words
    from routing.baselines import BM25Router, tool_text
    from routing.core import STOP
    reg, M, E, *_ = U.registry()
    bm = BM25Router([tool_text(t) for t in reg])
    ct = lambda s: {stem(w) for w in words(s) if w not in STOP and len(w) > 2}  # noqa: E731

    def item_stats(e, nd_ids):
        g = U.gold_tool(e)
        sc = dict(zip([c["tool_id"] for c in e["candidates"]], bm.scores(e)))
        rq = ct(e["request"])
        gt = ct(tool_text(g))
        per = []
        for c in e["candidates"]:
            if c["tool_id"] not in nd_ids:
                continue
            dt = ct(tool_text(c))
            g_only, d_only = rq & (gt - dt), rq & (dt - gt)
            per.append({"functionally_distinct": relation(g, c)[0] in FUNCTIONAL, "request_evidence": bool(g_only),
                        "request_favours_d": len(d_only) > len(g_only), "bm25_tie_or_win": sc[c["tool_id"]] >= sc[g["tool_id"]]})
        top = max(sc, key=sc.get)
        return {"n_nd": len(per), "description_supports": top == g["tool_id"],
                "lexically_ambiguous": any((not p["request_evidence"]) and p["bm25_tie_or_win"] for p in per),
                "contradicting": any(p["request_favours_d"] for p in per),
                "share_nd_distinct": float(np.mean([p["functionally_distinct"] for p in per])) if per else None,
                "share_nd_with_evidence": float(np.mean([p["request_evidence"] for p in per])) if per else None}
    res = {"decision": "D-093"}
    # ---- N9 diag (design data only; no predictions exist)
    diag = U.rows(U.DATASETS["n9_diag"][0])
    st = {e["id"]: item_stats(e, set(e["n9"]["relations"])) for e in diag}
    cell = collections.defaultdict(list)
    for e in diag:
        cell[(e["n9"]["density"], e["k"])].append((e, st[e["id"]]))
    summ = {}
    for (lvl, K), v in sorted(cell.items()):
        s = [x for _, x in v]
        summ[f"{lvl}:k{K}"] = {"n": len(v), "flagged": round(np.mean([e["provenance"]["flag_ambiguous"] for e, _ in v]), 3),
                              "lexically_ambiguous": round(np.mean([x["lexically_ambiguous"] for x in s]), 3),
                              "contradicting": round(np.mean([x["contradicting"] for x in s]), 3),
                              "gold_bm25_top1": round(np.mean([x["description_supports"] for x in s]), 3),
                              "nd_functionally_distinct": round(np.mean([x["share_nd_distinct"] for x in s if x["share_nd_distinct"] is not None]), 3) if lvl != "low" else None,
                              "nd_with_request_evidence": round(np.mean([x["share_nd_with_evidence"] for x in s if x["share_nd_with_evidence"] is not None]), 3) if lvl != "low" else None}
    # flagged vs unflagged within high density
    hi = [(e, st[e["id"]]) for e in diag if e["n9"]["density"] == "high"]
    by_flag = {}
    for f in (True, False):
        s = [x for e, x in hi if e["provenance"]["flag_ambiguous"] == f]
        by_flag[str(f)] = {"n": len(s), "lexically_ambiguous": round(np.mean([x["lexically_ambiguous"] for x in s]), 3),
                           "contradicting": round(np.mean([x["contradicting"] for x in s]), 3),
                           "nd_with_request_evidence": round(np.mean([x["share_nd_with_evidence"] for x in s]), 3)}
    res["n9_diag"] = {"by_density_k": summ, "high_density_by_flag": by_flag,
                      "note": "lexical proxies only; a request can identify a tool without sharing tokens (paraphrase)"}
    # ---- UTRB-v1: proxies + error association on unflagged items (existing forced-choice predictions)
    man = json.load(open(BM / "manifests/utrb_v1.json"))
    ann = man["annotations"]
    items = {e["id"]: e for e in U.rows(U.DATASETS["n2_eval"][0])}
    tool = [i for i in man["item_ids"] if ann[i]["label"] == "tool"]
    ust = {}
    for i in tool:
        e = items[i]
        g = U.gold_tool(e)
        gv = E.get((g["name"], g["description"]))
        nd = {c["tool_id"] for c in e["candidates"] if c["tool_id"] not in e["gold"] and gv is not None and (c["name"], c["description"]) in E
              and float(gv @ E[(c["name"], c["description"])]) >= 0.70}
        ust[i] = item_stats(e, nd)
    F = {}
    for m, a in (("sft_orig", "sftconv"), ("sft_hn", "hn248"), ("grpo_anc", "anc025"), ("qwen15_base", "n7sft")):
        rs = {r["id"]: r for r in U.rows(U.ROOT / f"results/pt_runs/n7b/sealed/t1.{a}.R_name.eval.jsonl")}
        F[m] = {i: float(rs[i]["forced_outcome"] == "correct_tool") for i in tool}
    assoc = {}
    for subset, keep in (("all", lambda i: True), ("unflagged", lambda i: not ann[i]["flag_ambiguous"]),
                         ("unflagged_and_not_lexically_ambiguous", lambda i: not ann[i]["flag_ambiguous"] and not ust[i]["lexically_ambiguous"])):
        out = {}
        for m, y in F.items():
            diffs, w = [], []
            per_k = {}
            for K in (5, 10, 20, 50, 100):
                ids = [i for i in tool if ann[i]["k"] == K and keep(i)]
                d = np.array([ann[i]["density70"] for i in ids], float)
                if len(ids) < 30:
                    continue
                lo_c, hi_c = np.quantile(d, 1 / 3), np.quantile(d, 2 / 3)
                lo = [y[i] for i in ids if ann[i]["density70"] <= lo_c]
                hi_ = [y[i] for i in ids if ann[i]["density70"] > hi_c]
                if lo and hi_:
                    per_k[str(K)] = {"low_tercile_acc": round(100 * np.mean(lo), 1), "high_tercile_acc": round(100 * np.mean(hi_), 1), "n": len(ids)}
                    diffs.append(np.mean(hi_) - np.mean(lo))
                    w.append(len(ids))
            out[m] = {"by_k": per_k, "weighted_high_minus_low_pp": round(100 * float(np.average(diffs, weights=w)), 1) if diffs else None}
        assoc[subset] = {"n_items": sum(1 for i in tool if keep(i)), "models": out}
    hd = [i for i in tool if ann[i]["high_density"]]
    sup = {"decision": "D-094", "note": "supplementary annotations of UTRB-v1 tool items (the frozen manifest is unchanged); lexical proxies",
           "definition": "lexically_ambiguous: some distractor at cosine >= 0.70 with no gold-specific request token and BM25 >= gold; "
                         "unambiguous_high_density: high_density and not flag_ambiguous and not lexically_ambiguous",
           "items": {i: {"lexically_ambiguous": ust[i]["lexically_ambiguous"], "contradicting": ust[i]["contradicting"],
                         "unambiguous_high_density": bool(ann[i]["high_density"] and not ann[i]["flag_ambiguous"] and not ust[i]["lexically_ambiguous"])}
                     for i in tool}}
    (BM / "manifests/utrb_v1_supplementary.json").write_text(json.dumps(sup, indent=1) + "\n")
    res["utrb_v1"] = {"tool_items": len(tool), "flagged": sum(ann[i]["flag_ambiguous"] for i in tool),
                      "lexically_ambiguous": sum(ust[i]["lexically_ambiguous"] for i in tool),
                      "lexically_ambiguous_high_density": sum(ust[i]["lexically_ambiguous"] for i in hd), "high_density_items": len(hd),
                      "contradicting": sum(ust[i]["contradicting"] for i in tool),
                      "gold_bm25_top1": round(np.mean([ust[i]["description_supports"] for i in tool]), 3),
                      "density_error_association_within_k": assoc}
    # ---- deferred human-validation packet (stratified; not annotated; gitignored)
    rng = random.Random(93002)
    packet = []
    for lvl in ("mid", "high"):
        for flag in (True, False):
            pool = [e for e in diag if e["n9"]["density"] == lvl and e["k"] in (50, 100) and e["provenance"]["flag_ambiguous"] == flag]
            for e in rng.sample(pool, min(30, len(pool))):
                packet.append(("n9_diag", e, sorted(e["n9"]["relations"])))
    hd_flag = [items[i] for i in hd if ann[i]["flag_ambiguous"]]
    hd_clean = [items[i] for i in hd if not ann[i]["flag_ambiguous"]]
    for e in rng.sample(hd_flag, min(30, len(hd_flag))) + rng.sample(hd_clean, min(30, len(hd_clean))):
        g = U.gold_tool(e)
        gv = E[(g["name"], g["description"])]
        nd = sorted((c for c in e["candidates"] if c["tool_id"] not in e["gold"] and (c["name"], c["description"]) in E),
                    key=lambda c: -float(gv @ E[(c["name"], c["description"])]))[:5]
        packet.append(("utrb_v1", e, [c["tool_id"] for c in nd]))
    outp = U.ROOT / "data/processed/pt/utrb"
    outp.mkdir(parents=True, exist_ok=True)
    with open(outp / "human_validation_packet.jsonl", "w") as f:
        for src, e, nd in packet:
            g = U.gold_tool(e)
            f.write(json.dumps({"item_id": e["id"], "source": src, "request": e["request"],
                                "assigned_gold": {"name": g["name"], "description": g["description"]},
                                "near_duplicates": [{"name": c["name"], "description": c["description"]} for c in e["candidates"] if c["tool_id"] in nd][:5],
                                "questions": ["Q1 Is the assigned gold tool correct for the request? (yes / no / unsure)",
                                              "Q2 Could any listed near-duplicate ALSO satisfy the request? (list names)",
                                              "Q3 Does the request contain enough information to choose exactly one tool? (yes / no)",
                                              "Q4 Do the descriptions support the assigned label? (yes / no)"]}) + "\n")
    pm = {"decision": "D-093", "status": "DEFERRED: not annotated (no human annotation in this phase)", "items": len(packet),
          "strata": dict(collections.Counter(f"{s}:{(e.get('n9') or {}).get('density', 'high')}:{'flag' if e['provenance'].get('flag_ambiguous') else 'clean'}"
                                             for s, e, _ in packet)),
          "file": "data/processed/pt/utrb/human_validation_packet.jsonl (gitignored)", "sha256": U.sha(outp / "human_validation_packet.jsonl"),
          "use_rule": "answers may only define registered exclusion lists before a freeze; never for training, tuning or selection; "
                      "the packet contains no model predictions"}
    (BM / "manifests/human_validation_packet.json").write_text(json.dumps(pm, indent=1) + "\n")
    res["human_validation_packet"] = pm
    (U.ROOT / "results/UTRB_quality.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"n9": summ, "by_flag": by_flag, "utrb": {k: v for k, v in res["utrb_v1"].items() if k != "density_error_association_within_k"}}, indent=1)[:5000])
    print(json.dumps(assoc, indent=1)[:4000])


if __name__ == "__main__":
    main()
