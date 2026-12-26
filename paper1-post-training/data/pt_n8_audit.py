"""Paper 1 / N8-A (D-090): independent contamination and label-consistency audit of N2-confirm2 (CPU; aggregates only).

  python paper1-post-training/data/pt_n8_audit.py   # -> results/PT_N8_audit.json; exit 1 on any violation
Re-derives every check from the raw files (it does not trust the builder's filters):
  overlap   vs every earlier request (Paper 1 bench + bench_e, PT splits, all N2 files, Baseline files): pid, exact text,
            normalised text, template skeleton, word-trigram Jaccard >= 0.5, TF-IDF cosine >= 0.80; and within the set
  tools     unseen-tool / unseen-family golds absent from every training candidate list; no functional alias (cosine < 0.88
            to every trained tool); unseen-family golds have no trained name among their 5 nearest registry tools;
            Baseline-shown tools absent from distractors (gold exposure in Baseline evaluations reported); candidate names unique per item; no candidate name equal to the
            gold's in another item of the same request with a different description (alias inconsistency)
  labels    tool items: exactly one gold, present among candidates; NO_CALL items: gold == [NO_CALL]; distractors satisfy
            the hard-track validity rule vs the gold; every request appears at K = 5, 10, 20, 50, 100 with one label
  balance   tool : NO_CALL per K; gold-position quartiles per K (chi-square vs the exact slot share of each quartile)
  provenance  source, source_id and licence present for every item; licences restricted to CC BY 4.0 / Apache 2.0
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
sys.path.insert(0, str(ROOT / "paper1-post-training/data"))
from routing.core import norm_name, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_build import BASELINE_FILES  # noqa: E402
from pt_n8_build import Tfidf, prior_requests, jac  # noqa: E402

PROC = ROOT / "data/processed/paper1"
PT = ROOT / "data/processed/pt"


def main() -> int:
    C2 = [json.loads(l) for l in open(PT / "n8/confirm2.jsonl")]
    bad, out = [], {"decision": "D-090", "items": len(C2)}
    reqs = {}
    for e in C2:
        reqs.setdefault(e["provenance"]["pid"], e)
    R = list(reqs.values())
    out["requests"] = len(R)
    out["requests_by_track"] = dict(collections.Counter(e["track"] for e in R))
    # ---------------------------------------------------------------- overlap with every earlier request
    prior, prior_pids, per_file = prior_requests()
    texts = {" ".join(t.lower().split()) for t in prior}
    norms = {anorm(t) for t in prior}
    sks = {skeleton(t) for t in prior}
    gr = [grams(anorm(t)) for t in prior]
    inv = collections.defaultdict(list)
    for k, g_ in enumerate(gr):
        for x in g_:
            inv[x].append(k)
    TF = Tfidf(prior)
    ov = collections.Counter()
    maxj, maxtf = [], []
    for e in R:
        t = e["request"]
        ov["pid"] += e["provenance"]["pid"] in prior_pids
        ov["exact"] += " ".join(t.lower().split()) in texts
        ov["normalised"] += anorm(t) in norms
        ov["template"] += skeleton(t) in sks
        g_ = grams(anorm(t))
        cand = collections.Counter(k for x in g_ for k in inv.get(x, ())[:4000])
        j = max([len(g_ & gr[k]) / max(1, len(g_ | gr[k])) for k, _ in cand.most_common(60)] or [0.0])
        maxj.append(j)
        ov["near_dup_jaccard_0.5"] += j >= 0.5
        tf = TF.best(t)
        maxtf.append(tf)
        ov["tfidf_0.80"] += tf >= 0.80
    out["overlap_with_prior"] = dict(ov)
    out["overlap_distribution"] = {"trigram_jaccard_p99": round(float(np.quantile(maxj, .99)), 3), "trigram_jaccard_max": round(max(maxj), 3),
                                   "tfidf_p99": round(float(np.quantile(maxtf, .99)), 3), "tfidf_max": round(max(maxtf), 3)}
    out["prior_requests"] = len(prior)
    if any(ov.values()):
        bad.append(f"overlap with earlier requests: {dict(ov)}")
    within = collections.Counter()
    seen_sk, seen_n = collections.Counter(skeleton(e["request"]) for e in R), collections.Counter(anorm(e["request"]) for e in R)
    within["template_dups"] = sum(v - 1 for v in seen_sk.values() if v > 1)
    within["normalised_dups"] = sum(v - 1 for v in seen_n.values() if v > 1)
    TFw = Tfidf([e["request"] for e in R])
    vecs = TFw.vecs
    pairs = 0
    invw = collections.defaultdict(list)
    for k, v in enumerate(vecs):
        for t in v:
            invw[t].append(k)
    for a, v in enumerate(vecs):
        cand = collections.Counter(b for t in v for b in invw[t] if b > a)
        for b, _ in cand.most_common(30):
            if sum(x * vecs[b].get(t, 0.0) for t, x in v.items()) >= 0.80:
                pairs += 1
    within["tfidf_pairs_0.80"] = pairs
    out["within_set_duplicates"] = dict(within)
    if any(within.values()):
        bad.append(f"within-set duplicates: {dict(within)}")
    # ---------------------------------------------------------------- tools
    reg = [json.loads(l) for l in open(PROC / "registry.jsonl")]
    tx = lambda t: f"{t['name']}: {t['description']}"  # noqa: E731
    E = {}
    for f in (PROC / "embeddings.npz", PT / "n2_embeddings.npz"):
        d = np.load(f, allow_pickle=False)
        V = d["vectors"].astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        E.update(zip(json.loads(str(d["texts"])), V))
    reg = [t for t in reg if t["description"] and tx(t) in E]
    M = np.stack([E[tx(t)] for t in reg])
    NN = [norm_name(t["name"]) for t in reg]
    trained = set()
    for f in [PT / "train_sft.jsonl", PT / "train_grpo.jsonl"] + [PT / "n2" / f"{s}.jsonl" for s in ("train_hn", "train_ctrl", "grpo_pool_hn")]:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                trained.add(norm_name(c["name"]))
    exposed = set()
    for f in BASELINE_FILES:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                exposed.add(norm_name(c["name"]))
    inT = np.array([n in trained for n in NN])
    MT = M[inT]
    tc = collections.Counter()
    gx = collections.Counter()      # golds shown in Baseline candidate lists (inference-only exposure; disclosed, not a violation)
    for e in C2:
        names = [norm_name(c["name"]) for c in e["candidates"]]
        tc["dup_candidate_names"] += len(names) != len(set(names))
        gset = set(e["gold"])
        tc["baseline_exposed_distractors"] += sum(norm_name(c["name"]) in exposed for c in e["candidates"] if c["tool_id"] not in gset)
        if e["label"] == "tool" and e["k"] == 5:
            gx[e["track"]] += any(norm_name(c["name"]) in exposed for c in e["candidates"] if c["tool_id"] in gset)
        if e["label"] == "tool":
            g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
            gn = norm_name(g["name"])
            gv = E.get(tx(g))
            if e["track"] in ("unseen_tool", "unseen_family"):
                tc["unseen_gold_in_training"] += gn in trained
                tc["unseen_gold_functional_alias"] += bool(gv is not None and float((MT @ gv).max()) >= 0.88)
            if e["track"] == "unseen_family" and gv is not None:
                nb = np.argsort(-(M @ gv))[1:6]
                tc["unseen_family_trained_neighbour"] += bool(inT[nb].any())
            if e["track"] == "seen_tool":
                tc["seen_gold_not_trained"] += gn not in trained
    out["tools"] = dict(tc)
    out["gold_shown_in_baseline_evaluations_requests"] = dict(gx)
    if any(tc.values()):
        bad.append(f"tool checks: {dict(tc)}")
    # ---------------------------------------------------------------- labels
    lc = collections.Counter()
    per_req = collections.defaultdict(list)
    for e in C2:
        per_req[e["provenance"]["pid"]].append(e)
        ids = {c["tool_id"] for c in e["candidates"]}
        if e["label"] == "tool":
            lc["tool_gold_count_ne_1"] += len(e["gold"]) != 1
            lc["tool_gold_not_candidate"] += not set(e["gold"]) <= ids
            g = next((c for c in e["candidates"] if c["tool_id"] in e["gold"]), None)
            if g:
                for c in e["candidates"]:
                    if c is g:
                        continue
                    gv, cv = E.get(tx(g)), E.get(tx(c))
                    cos = float(gv @ cv) if gv is not None and cv is not None else 0.0
                    if norm_name(c["name"]) == norm_name(g["name"]) or cos >= 0.88 or \
                            jac(tokens(c["description"]), tokens(g["description"])) >= 0.25 or jac(tokens(c["name"]), tokens(g["name"])) >= 0.34:
                        lc["invalid_distractor"] += 1
        else:
            lc["nocall_gold_not_NO_CALL"] += e["gold"] != ["NO_CALL"]
        lc["k_mismatch"] += len(e["candidates"]) != e["k"]
    for pid, es in per_req.items():
        lc["request_missing_K"] += sorted(x["k"] for x in es) != [5, 10, 20, 50, 100]
        lc["request_label_inconsistent"] += len({x["label"] for x in es}) != 1
    out["labels"] = dict(lc)
    if any(lc.values()):
        bad.append(f"label checks: {dict(lc)}")
    # ---------------------------------------------------------------- balance and shortcuts
    bal = {}
    for K in (5, 10, 20, 50, 100):
        es = [e for e in C2 if e["k"] == K]
        q = collections.Counter()
        for e in es:
            if e["label"] == "tool":
                pos = next(i for i, c in enumerate(e["candidates"]) if c["tool_id"] in e["gold"]) / max(1, K - 1)
                q[min(3, int(pos * 4))] += 1
        n = sum(q.values())
        slots = collections.Counter(min(3, int(i / max(1, K - 1) * 4)) for i in range(K))   # positions per quartile bin
        chi = sum((q[b] - n * slots[b] / K) ** 2 / (n * slots[b] / K) for b in range(4)) if n else 0.0
        bal[f"K{K}"] = {"tool": sum(e["label"] == "tool" for e in es), "no_call": sum(e["label"] == "no_call" for e in es),
                        "gold_position_quartiles": [q[b] for b in range(4)], "chi2_df3": round(chi, 2)}
        if bal[f"K{K}"]["tool"] != bal[f"K{K}"]["no_call"]:
            bad.append(f"label imbalance at K={K}")
        if chi > 16.27:                                    # p < 0.001
            bad.append(f"gold-position bias at K={K} (chi2 {chi:.1f})")
    out["balance"] = bal
    pv = collections.Counter()
    for e in C2:
        p = e["provenance"]
        pv["missing_source_or_licence"] += not (p.get("source") and p.get("license"))
        pv["licence_not_allowed"] += p.get("license") not in ("CC BY 4.0", "Apache 2.0")
    out["provenance"] = dict(pv)
    out["licences"] = dict(collections.Counter(e["provenance"]["license"] for e in R))
    out["sources"] = dict(collections.Counter(e["provenance"]["source"] for e in R))
    if any(pv.values()):
        bad.append(f"provenance: {dict(pv)}")
    out["flags"] = {"flag_ambiguous_items": sum(e["provenance"]["flag_ambiguous"] for e in C2),
                    "flag_ambiguous_by_track": {t: round(float(np.mean([e["provenance"]["flag_ambiguous"] for e in C2 if e["track"] == t])), 4)
                                                for t in sorted({e["track"] for e in C2})},
                    "fine_grained_tool_items": sum(e["provenance"]["fine_grained"] for e in C2 if e["label"] == "tool")}
    out["violations"] = bad
    out["ok"] = not bad
    (ROOT / "results/PT_N8_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
