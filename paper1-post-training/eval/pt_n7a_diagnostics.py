"""Paper 1 / N7-A (D-089): CPU-only decision-decoupling diagnostics on EXISTING predictions (no inference, no node access).

  python paper1-post-training/eval/pt_n7a_diagnostics.py   # -> results/PT_N7A_diagnostics.json

Decision 1 (when to call) vs Decision 2 (which tool). Every metric's denominator is stated in DEFS below.
Data (all already produced; nothing is re-run):
  N2 dev (960 items) and N2 eval (3,000 items; inspected in D-086 / D-087, so descriptive, not confirmatory), every arm;
  historical benchmarks kept SEPARATE: Paper 1 confirm hard (300 tool items) and Baseline scale K = 50 / 100 (600), where
  existing Kimi K3.1 predictions exist on identical items / prompts / scoring.
Call score: every local prediction row stores first-token probabilities (top-20 log-probs of the greedy request):
  p_call = mass of first tokens that are prefixes of a candidate tool name, p_nc = mass of prefixes of "NO_CALL"
  (shared prefixes split evenly).  s = log p_call - log p_nc.  Kimi has no scores (greedy metrics only).
Exact CPU analyses: (1) threshold-free call detection, AUROC of s for tool vs NO_CALL items; (2) DOWNWARD call-rate
matching: a model may abstain on its own calls with s < tau (tau fitted on dev to match a reference model's dev call
rate); the outcome of turning a call into NO_CALL is known (correct_no_call / missed_call), so this is exact. Upward
matching (forcing calls) needs the tool a model would pick and is N7-B (GPU), not done here.
CIs: cluster bootstrap by request (pid), 2,000 draws, seed 0; the dev-fitted tau is held fixed (its dev uncertainty is not
propagated).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402

N2 = ROOT / "data/processed/pt/n2"
D4, D4G = ROOT / "results/pt_runs/n4", ROOT / "results/pt_runs/n4g"
BED = Path("/Volumes/kingston/paper/model-serving/bedrock-runtime/results/tool_routing")
KIMI = {"fhard": "20261225T174347Z-56167f", "fscale": "20261225T180404Z-f9e597"}
B = 2000
NC = "NO_CALL"

DEFS = {
    "joint_accuracy": "(correct_tool + correct_no_call) / all items",
    "call_rate": "items whose prediction is a candidate tool / all items (invalid outputs are neither call nor NO_CALL)",
    "invalid_rate": "invalid outputs / all items",
    "call_precision": "called items whose label is tool / called items (Decision 1 precision; ignores which tool)",
    "call_recall": "tool items that were called / tool items (Decision 1 recall)",
    "end_to_end_call_precision": "correct_tool / called items",
    "no_call_accuracy": "correct_no_call / NO_CALL items",
    "unnecessary_call_rate": "unnecessary_call / NO_CALL items",
    "missed_call_rate": "missed_call / tool items",
    "wrong_tool_rate": "wrong_tool / tool items",
    "correct_tool_accuracy": "correct_tool / tool items",
    "conditional_tool_accuracy": "correct_tool / tool items that the model called (a MODEL-SELECTED subset: not comparable across models causally)",
    "call_auroc": "AUROC of s = log p_call - log p_nc separating tool items (positive) from NO_CALL items; threshold-free Decision 1",
}
ARMS = {  # name -> (dir, model tag)
    "Base": (D4, "n3sft"), "S-conv": (D4, "sftconv"), "G-conv": (D4, "grpoconv"), "S-ctrl": (D4, "ctrl248"), "S-HN": (D4, "hn248"),
    "S-HN-cur": (D4, "cur186"), "S-HN start": (D4G, "n4grpo"), "G-uni": (D4G, "uni025"), "G-dyn": (D4G, "dyn050"), "G-anchor": (D4G, "anc025")}
REF = {"Base": "S-HN", "S-conv": "S-HN", "G-conv": "S-HN", "S-ctrl": "S-HN", "S-HN-cur": "S-HN",
       "G-uni": "S-HN start", "G-dyn": "S-HN start", "G-anchor": "S-HN start"}   # downward matching target per arm
PAIRS = [("S-ctrl", "S-HN"), ("S-conv", "S-HN"), ("Base", "S-conv"), ("Base", "S-HN"), ("S-HN", "S-HN-cur"), ("S-HN LoRA", "S-HN start"),
         ("S-HN start", "G-uni"), ("S-HN start", "G-dyn"), ("S-HN start", "G-anchor"), ("G-uni", "G-dyn"), ("G-uni", "G-anchor"), ("S-ctrl", "G-uni")]
STOP = set("the a an and or of to for in on with by is are be this that from as at it its into using use your you can get given".split())


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def items(p):
    return {e["id"]: e for e in map(json.loads, open(p))}


def toks(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 2 and w not in STOP}


def score(r):
    if r.get("p_call") is None:
        return None
    return float(np.log(max(r["p_call"], 1e-12)) - np.log(max(r["p_nc"], 1e-12)))


def outcomes(rows, ev, ids, tau=None):
    """greedy outcome, or with a downward threshold: a call with s < tau becomes NO_CALL"""
    out = []
    for i in ids:
        r, e = rows[i], ev[i]
        pred = r["pred"]
        if tau is not None and pred not in (NC, "INVALID") and score(r) is not None and score(r) < tau:
            pred = NC
        out.append(X.outcome_x(pred, e))
    return out


def metrics(outs, labels):
    n = len(outs)
    nt = sum(l == "tool" for l in labels)
    nn = n - nt
    c = lambda o: sum(x == o for x in outs)  # noqa: E731
    called = c("correct_tool") + c("wrong_tool") + c("unnecessary_call")
    called_tool = c("correct_tool") + c("wrong_tool")
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"n": n, "n_tool": nt, "n_no_call": nn, "joint_accuracy": r(c("correct_tool") + c("correct_no_call"), n),
            "call_rate": r(called, n), "invalid_rate": r(c("invalid_output"), n), "call_precision": r(called_tool, called),
            "call_recall": r(called_tool, nt), "end_to_end_call_precision": r(c("correct_tool"), called),
            "no_call_accuracy": r(c("correct_no_call"), nn), "unnecessary_call_rate": r(c("unnecessary_call"), nn),
            "missed_call_rate": r(c("missed_call"), nt), "wrong_tool_rate": r(c("wrong_tool"), nt),
            "correct_tool_accuracy": r(c("correct_tool"), nt), "conditional_tool_accuracy": r(c("correct_tool"), called_tool),
            "n_called_tool_items": called_tool}


def clusters(ev, ids):
    keys = {}
    return np.array([keys.setdefault(ev[i]["provenance"]["pid"], len(keys)) for i in ids]), len(keys)


def draws(G, seed=0):
    return np.random.default_rng(seed).integers(0, G, size=(B, G))


def cmean(v, cid, G, dr):
    """cluster-bootstrap mean of per-item values v (ratio of cluster sums)"""
    s, n = np.bincount(cid, weights=v, minlength=G), np.bincount(cid, minlength=G).astype(float)
    m = s[dr].sum(1) / n[dr].sum(1)
    return round(float(v.mean()), 4), [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def wauc(s, y, w):
    """weighted AUROC (ties = 1/2)"""
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    _, start, cnt = np.unique(s, return_index=True, return_counts=True)
    wn = np.where(y == 0, w, 0.0)
    wp = np.where(y == 1, w, 0.0)
    gn = np.add.reduceat(wn, start)
    gp = np.add.reduceat(wp, start)
    below = np.cumsum(gn) - gn
    num = (gp * (below + 0.5 * gn)).sum()
    den = wp.sum() * wn.sum()
    return num / den if den else float("nan")


def auroc(rows_list, ev, ids, seed=0):
    """AUROC per model + paired bootstrap (same cluster draws); rows_list: list of row dicts"""
    y = np.array([int(ev[i]["label"] == "tool") for i in ids])
    if y.min() == y.max():
        return None
    cid, G = clusters(ev, ids)
    dr = draws(G, seed)
    S = [np.array([score(R[i]) for i in ids], dtype=float) for R in rows_list]
    pt = [wauc(s, y, np.ones(len(s))) for s in S]
    bs = np.zeros((B, len(S)))
    for b in range(B):
        w = np.bincount(dr[b], minlength=G)[cid].astype(float)
        bs[b] = [wauc(s, y, w) for s in S]
    return pt, bs


def ci(x):
    return [round(float(np.quantile(x, .025)), 4), round(float(np.quantile(x, .975)), 4)]


def fit_tau(rows, dev, target_rate):
    """largest-call-rate threshold whose dev call rate (downward abstention) is <= target_rate"""
    ids = sorted(dev)
    called = sorted(score(rows[i]) for i in ids if rows[i]["pred"] not in (NC, "INVALID") and score(rows[i]) is not None)
    keep = int(np.floor(target_rate * len(ids)))
    if keep >= len(called):
        return None
    drop = len(called) - keep
    return float((called[drop - 1] + called[drop]) / 2) if drop < len(called) else float("inf")


def transitions(ra, rb, ev, ids):
    """counts of outcome pairs (A -> B) on the same items"""
    t = {}
    for i in ids:
        a, b = X.outcome_x(ra[i]["pred"], ev[i]), X.outcome_x(rb[i]["pred"], ev[i])
        t[f"{a}->{b}"] = t.get(f"{a}->{b}", 0) + 1
    return t


def decompose(ra, rb, ev, ids):
    """change in tool-item accuracy split into call-behaviour and discrimination parts (exactly additive), NO_CALL change"""
    tool = [i for i in ids if ev[i]["label"] == "tool"]
    noc = [i for i in ids if ev[i]["label"] == "no_call"]
    out = {}
    if tool:
        cid, G = clusters(ev, tool)
        dr = draws(G)
        oa = [X.outcome_x(ra[i]["pred"], ev[i]) for i in tool]
        ob = [X.outcome_x(rb[i]["pred"], ev[i]) for i in tool]
        nc_ = ("missed_call", "invalid_output")
        call = np.array([(a in nc_ and b == "correct_tool") - (a == "correct_tool" and b in nc_) for a, b in zip(oa, ob)], dtype=float)
        disc = np.array([(a == "wrong_tool" and b == "correct_tool") - (a == "correct_tool" and b == "wrong_tool") for a, b in zip(oa, ob)], dtype=float)
        tot = call + disc
        both = np.array([a in ("correct_tool", "wrong_tool") and b in ("correct_tool", "wrong_tool") for a, b in zip(oa, ob)])
        out["tool_items"] = {"n": len(tool), "delta_correct_tool": cmean(tot, cid, G, dr), "call_behaviour_part": cmean(call, cid, G, dr),
                             "discrimination_part": cmean(disc, cid, G, dr),
                             "nocall_to_correct": int(sum(a in nc_ and b == "correct_tool" for a, b in zip(oa, ob))),
                             "nocall_to_wrong": int(sum(a in nc_ and b == "wrong_tool" for a, b in zip(oa, ob))),
                             "correct_to_nocall": int(sum(a == "correct_tool" and b in nc_ for a, b in zip(oa, ob))),
                             "wrong_to_nocall": int(sum(a == "wrong_tool" and b in nc_ for a, b in zip(oa, ob))),
                             "wrong_to_correct": int(sum(a == "wrong_tool" and b == "correct_tool" for a, b in zip(oa, ob))),
                             "correct_to_wrong": int(sum(a == "correct_tool" and b == "wrong_tool" for a, b in zip(oa, ob))),
                             "wrong_to_other_wrong": int(sum(a == "wrong_tool" and b == "wrong_tool" and ra[i]["pred"] != rb[i]["pred"]
                                                             for a, b, i in zip(oa, ob, tool)))}
        if both.sum():
            cb, Gb = clusters(ev, [i for i, k in zip(tool, both) if k])
            dd = np.array([(b == "correct_tool") - (a == "correct_tool") for a, b, k in zip(oa, ob, both) if k], dtype=float)
            out["tool_items"]["common_called_subset"] = {"n": int(both.sum()), "acc_A": round(float(np.mean([a == "correct_tool" for a, k in zip(oa, both) if k])), 4),
                                                         "acc_B": round(float(np.mean([b == "correct_tool" for b, k in zip(ob, both) if k])), 4),
                                                         "delta": cmean(dd, cb, Gb, draws(Gb))}
    if noc:
        cid, G = clusters(ev, noc)
        d = np.array([X.correct(X.outcome_x(rb[i]["pred"], ev[i])) - X.correct(X.outcome_x(ra[i]["pred"], ev[i])) for i in noc], dtype=float)
        out["nocall_items"] = {"n": len(noc), "delta_no_call_accuracy": cmean(d, cid, G, draws(G)),
                               "call_to_abstain": int(sum(not X.correct(X.outcome_x(ra[i]["pred"], ev[i])) and X.correct(X.outcome_x(rb[i]["pred"], ev[i])) for i in noc)),
                               "abstain_to_call": int(sum(X.correct(X.outcome_x(ra[i]["pred"], ev[i])) and not X.correct(X.outcome_x(rb[i]["pred"], ev[i])) for i in noc))}
    return out


def paired_metric_delta(oa, ob, ev, ids, f, dom):
    sel = [k for k, i in enumerate(ids) if dom(ev[i])]
    if not sel:
        return None
    ii = [ids[k] for k in sel]
    cid, G = clusters(ev, ii)
    d = np.array([f(ob[k]) - f(oa[k]) for k in sel], dtype=float)
    return cmean(d, cid, G, draws(G))


def main() -> int:
    OUT = {"decision": "D-089", "status": "CPU-only diagnostics on existing predictions; N2 eval previously inspected (descriptive)",
           "definitions": DEFS, "arms": {k: v[1] for k, v in ARMS.items()}}
    dev, ev = items(N2 / "dev.jsonl"), items(N2 / "eval.jsonl")
    R = {k: load(d / "sealed" / f"final_eval.{m}.R_name.eval.jsonl") for k, (d, m) in ARMS.items()}
    R["S-HN LoRA"] = R["S-HN"]
    RD = {k: load(d / f"n2dev.{m}.R_name.dev.jsonl") for k, (d, m) in ARMS.items()}
    ids = sorted(ev)
    lab = [ev[i]["label"] for i in ids]
    # ---------------------------------------------------------------- per-model decision metrics (eval and dev)
    OUT["eval_metrics"] = {k: metrics(outcomes(R[k], ev, ids), lab) for k in ARMS}
    dids = sorted(dev)
    OUT["dev_metrics"] = {k: metrics(outcomes(RD[k], dev, dids), [dev[i]["label"] for i in dids]) for k in ARMS}
    OUT["dev_metrics_all_checkpoints"] = {}
    for d in (D4, D4G):
        for p in sorted(d.glob("n2dev.*.R_name.dev.jsonl")):
            OUT["dev_metrics_all_checkpoints"][p.name.split(".")[1]] = metrics(outcomes(load(p), dev, dids), [dev[i]["label"] for i in dids])
    # ---------------------------------------------------------------- Decision 1, threshold-free: call AUROC (eval, dev)
    names = list(ARMS)
    for tag, rows, it, ii in (("eval", R, ev, ids), ("dev", RD, dev, dids)):
        pt, bs = auroc([rows[k] for k in names], it, ii)
        OUT[f"call_auroc_{tag}"] = {k: {"auroc": round(pt[j], 4), "ci95": ci(bs[:, j])} for j, k in enumerate(names)}
        OUT[f"call_auroc_{tag}_paired"] = {f"{b} - {a}": {"delta": round(pt[names.index(b)] - pt[names.index(a)], 4),
                                                           "ci95": ci(bs[:, names.index(b)] - bs[:, names.index(a)])}
                                           for a, b in PAIRS if a in names and b in names}
    # ---------------------------------------------------------------- transitions and decomposition (eval)
    OUT["transitions_eval"] = {f"{a} -> {b}": transitions(R[a], R[b], ev, ids) for a, b in PAIRS}
    OUT["decomposition_eval"] = {f"{a} -> {b}": decompose(R[a], R[b], ev, ids) for a, b in PAIRS}
    # ---------------------------------------------------------------- downward call-rate matching (tau on dev only)
    M = {}
    for a, ref in REF.items():
        target = OUT["dev_metrics"][ref]["call_rate"]
        tau = fit_tau(RD[a], dev, target)
        rec = {"reference": ref, "reference_dev_call_rate": target, "tau": tau}
        if tau is None:
            rec["note"] = "arm already calls no more than the reference on dev"
            M[a] = rec
            continue
        oa_dev = outcomes(RD[a], dev, dids, tau)
        oa = outcomes(R[a], ev, ids, tau)
        ob = outcomes(R[ref], ev, ids)
        rec["dev_after"] = metrics(oa_dev, [dev[i]["label"] for i in dids])
        rec["eval_after"] = metrics(oa, lab)
        rec["eval_reference"] = OUT["eval_metrics"][ref]
        corr = lambda o: float(X.correct(o))  # noqa: E731
        rec["eval_delta_vs_reference"] = {   # matched arm minus reference
            "joint": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: True),
            "correct_tool_tool_items": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: e["label"] == "tool"),
            "no_call_accuracy": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: e["label"] == "no_call"),
            "K50_100_joint": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: e["k"] in (50, 100)),
            "unseen_tool": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: e["track"] == "unseen_tool"),
            "unseen_family": paired_metric_delta(ob, oa, ev, ids, corr, lambda e: e["track"] == "unseen_family")}
        M[a] = rec
    OUT["matched_call_rate_downward"] = M
    # downward operating curves on eval (descriptive sweep: tool accuracy vs NO_CALL accuracy, risk vs coverage)
    curves = {}
    for k in names:
        sc = sorted({score(R[k][i]) for i in ids if R[k][i]["pred"] not in (NC, "INVALID")})
        qs = [None] + [float(np.quantile(sc, q)) for q in np.linspace(0.02, 0.98, 25)]
        pts = []
        for t in qs:
            m = metrics(outcomes(R[k], ev, ids, t), lab)
            called = round(m["call_rate"] * m["n"])
            risk = 1 - (m["end_to_end_call_precision"] or 0) if called else 0.0
            pts.append({"tau": t, "call_rate": m["call_rate"], "correct_tool_accuracy": m["correct_tool_accuracy"],
                        "no_call_accuracy": m["no_call_accuracy"], "joint": m["joint_accuracy"], "selective_risk": round(risk, 4)})
        curves[k] = pts
    OUT["downward_curves_eval"] = curves
    # ---------------------------------------------------------------- candidate-set complexity subsets (eval)
    import pt_n1_failure as N1
    E = N1.emb()
    tx = lambda c: f"{c['name']}: {c['description']}"  # noqa: E731
    sem, lex = {}, {}
    for i, e in ev.items():
        dis = [c for c in e["candidates"] if c["tool_id"] not in e["gold"]]
        rq = toks(e["request"])
        lex[i] = max(len(rq & toks(tx(c))) / max(1, len(rq | toks(tx(c)))) for c in dis)
        if e["label"] == "tool":
            g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
            if tx(g) in E and all(tx(c) in E for c in dis):
                sem[i] = max(float(E[tx(g)] @ E[tx(c)]) for c in dis)
    sem_med = float(np.median(list(sem.values())))
    lex_med = float(np.median(list(lex.values())))
    OUT["subset_definitions"] = {
        "K": "candidate-set size", "track": "seen_tool / unseen_tool / unseen_family (tool items) + all NO_CALL items at the same K for AUROC",
        "semantic_hard": f"tool items whose most gold-similar distractor has bge-m3 cosine >= median ({sem_med:.3f}); "
                         f"coverage {len(sem)} of 2250 tool items; NO_CALL items have no gold, so this subset is tool-only",
        "lexical_high": f"items whose max request-distractor token Jaccard >= median ({lex_med:.3f}) (tool and NO_CALL items)",
        "flagged": "provenance.flag_ambiguous (a distractor at cosine 0.80-0.88 to the gold); NOT relabelled"}
    nocall_by_k = {K: [i for i in ids if ev[i]["label"] == "no_call" and ev[i]["k"] == K] for K in (5, 10, 20, 50, 100)}
    subsets = {f"K{K}": (lambda e, K=K: e["k"] == K) for K in (5, 10, 20, 50, 100)}
    subsets.update({"seen_tool": lambda e: e["track"] == "seen_tool", "unseen_tool": lambda e: e["track"] == "unseen_tool",
                    "unseen_family": lambda e: e["track"] == "unseen_family",
                    "semantic_hard": lambda e: e["id"] in sem and sem[e["id"]] >= sem_med,
                    "semantic_easy": lambda e: e["id"] in sem and sem[e["id"]] < sem_med,
                    "lexical_high": lambda e: lex[e["id"]] >= lex_med, "lexical_low": lambda e: lex[e["id"]] < lex_med,
                    "flagged": lambda e: e["provenance"]["flag_ambiguous"], "unflagged": lambda e: not e["provenance"]["flag_ambiguous"]})
    SUB = {}
    key_pairs = [("S-ctrl", "S-HN"), ("S-conv", "S-HN"), ("S-HN start", "G-uni"), ("S-HN start", "G-anchor"), ("Base", "S-conv")]
    for sn, f in subsets.items():
        ii = [i for i in ids if f(ev[i])]
        blk = {"n": len(ii), "metrics": {k: metrics(outcomes(R[k], ev, ii), [ev[i]["label"] for i in ii]) for k in names}}
        # AUROC: tool-only subsets use all NO_CALL items (same K mix) as negatives
        ai = ii if any(ev[i]["label"] == "no_call" for i in ii) else ii + [j for K in (5, 10, 20, 50, 100) for j in nocall_by_k[K]]
        pt, bs = auroc([R[k] for k in names], ev, ai)
        blk["call_auroc"] = {k: {"auroc": round(pt[j], 4), "ci95": ci(bs[:, j])} for j, k in enumerate(names)}
        blk["call_auroc_negatives"] = "subset" if ai is ii else "all NO_CALL items"
        blk["decomposition"] = {f"{a} -> {b}": decompose(R[a], R[b], ev, ii) for a, b in key_pairs}
        SUB[sn] = blk
    OUT["subsets_eval"] = SUB
    # ---------------------------------------------------------------- EXPLORATORY: two-stage composite of existing predictions
    # (Method A in miniature, no training): Decision 1 = S-HN call score s >= tau (tau maximises DEV joint accuracy);
    # Decision 2 = the S-conv greedy tool (fallback: the S-HN tool; if neither model named a tool -> NO_CALL).
    def composite(det, selr, it, ii, tau):
        out = []
        for i in ii:
            sc = score(det[i])
            if sc is None or sc < tau:
                pred = NC
            else:
                pred = selr[i]["pred"] if selr[i]["pred"] not in (NC, "INVALID") else (det[i]["pred"] if det[i]["pred"] not in (NC, "INVALID") else NC)
            out.append(X.outcome_x(pred, it[i]))
        return out
    CO = {}
    for det_n, sel_n in (("S-HN", "S-conv"), ("S-HN start", "S-conv"), ("S-HN", "S-HN")):
        dl = [dev[i]["label"] for i in dids]
        grid = sorted({round(score(RD[det_n][i]), 2) for i in dids})
        best = max(grid, key=lambda t: (metrics(composite(RD[det_n], RD[sel_n], dev, dids, t), dl)["joint_accuracy"], -t))
        oe = composite(R[det_n], R[sel_n], ev, ids, best)
        rec = {"call_detector": det_n, "selector": sel_n, "tau_dev": best, "dev": metrics(composite(RD[det_n], RD[sel_n], dev, dids, best), dl),
               "eval": metrics(oe, lab), "eval_by_K": {f"K{K}": metrics([o for o, i in zip(oe, ids) if ev[i]["k"] == K], [ev[i]["label"] for i in ids if ev[i]["k"] == K])
                                                          for K in (5, 10, 20, 50, 100)}}
        corr = lambda o: float(X.correct(o))  # noqa: E731
        for ref in ("S-HN", "S-conv", "G-uni"):
            orf = outcomes(R[ref], ev, ids)
            rec[f"delta_vs_{ref}"] = {"joint": paired_metric_delta(orf, oe, ev, ids, corr, lambda e: True),
                                      "correct_tool_tool_items": paired_metric_delta(orf, oe, ev, ids, corr, lambda e: e["label"] == "tool"),
                                      "no_call_accuracy": paired_metric_delta(orf, oe, ev, ids, corr, lambda e: e["label"] == "no_call"),
                                      "K50_100_joint": paired_metric_delta(orf, oe, ev, ids, corr, lambda e: e["k"] in (50, 100)),
                                      "unseen_family": paired_metric_delta(orf, oe, ev, ids, corr, lambda e: e["track"] == "unseen_family")}
        CO[f"{det_n} detector + {sel_n} selector"] = rec
    OUT["exploratory_two_stage_composite"] = {"status": "POST-HOC EXPLORATORY on the previously inspected N2 eval; tau chosen on dev only; "
                                                        "not a trained method; needs the fresh confirmation set", **CO}
    # ---------------------------------------------------------------- historical benchmarks (separate; Kimi only here)
    H = {}
    for tag, f in (("fhard", N2 / "final_confirm_hard.jsonl"), ("fscale", N2 / "final_scale_k50_100.jsonl")):
        it = items(f)
        hi = sorted(it)
        rows = {k: load(d / "sealed" / f"final_{tag}.{m}.R_name.confirm.jsonl") for k, (d, m) in ARMS.items()}
        kp = BED / KIMI[tag] / "results.jsonl"
        if kp.exists():
            kr = {r["id"]: {"pred": r["pred"]} for r in map(json.loads, open(kp)) if r["ok"]}
            if all(i in kr for i in hi):
                rows["Kimi K3.1"] = kr
        hl = [it[i]["label"] for i in hi]
        blk = {"n": len(hi), "metrics": {k: metrics(outcomes(v, it, hi), hl) for k, v in rows.items()}}
        hp = [("S-conv", "Kimi K3.1"), ("S-HN", "Kimi K3.1"), ("S-conv", "S-HN"), ("S-HN start", "G-uni")]
        blk["decomposition"] = {f"{a} -> {b}": decompose(rows[a], rows[b], it, hi) for a, b in hp if a in rows and b in rows}
        if tag == "fscale":
            for K in (50, 100):
                kk = [i for i in hi if it[i]["k"] == K]
                blk[f"K{K}_metrics"] = {k: metrics(outcomes(v, it, kk), [it[i]["label"] for i in kk]) for k, v in rows.items()}
        H[tag] = blk
    OUT["historical_benchmarks"] = H
    (ROOT / "results/PT_N7A_diagnostics.json").write_text(json.dumps(OUT, indent=1) + "\n")
    print("wrote results/PT_N7A_diagnostics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
