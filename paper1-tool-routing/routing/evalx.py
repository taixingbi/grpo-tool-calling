"""P1-E evaluation helpers: outcomes with acceptable sets, decision rules on stored scores, threshold fitting on dev,
clustered paired bootstrap, McNemar, calibration (ECE / Brier / Platt). Pure numpy; no model access."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .core import NO_CALL, OUTCOMES, wilson

CORE = ("std", "nc_irrelevant", "nc_removed", "similar", "lex_low", "family")
PROVISIONAL = ("nc_near_miss", "lex_trap", "equiv")


def outcome_x(pred, ex):
    """outcome with multi-gold (gold list) and ambiguous items (acceptable list: NO_CALL or a flagged tool)"""
    ids = {c["tool_id"] for c in ex["candidates"]}
    if pred != NO_CALL and pred not in ids:
        return "invalid_output"
    if ex.get("acceptable"):
        return "correct_no_call" if pred == NO_CALL else ("correct_tool" if pred in ex["acceptable"] else "unnecessary_call")
    if ex["label"] == "no_call":
        return "correct_no_call" if pred == NO_CALL else "unnecessary_call"
    if pred == NO_CALL:
        return "missed_call"
    return "correct_tool" if pred in ex["gold"] else "wrong_tool"


def correct(o):
    return o in ("correct_no_call", "correct_tool")


def summarize(outs: list[str], labels: list[str]) -> dict:
    oc = Counter(outs)
    n = len(outs)
    n_nc = sum(l == "no_call" for l in labels)
    n_t = n - n_nc
    called = oc["unnecessary_call"] + oc["correct_tool"] + oc["wrong_tool"]
    k = oc["correct_no_call"] + oc["correct_tool"]
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"n": n, "n_tool": n_t, "n_no_call": n_nc, "joint_accuracy": r(k, n), "joint_accuracy_ci95": wilson(k, n),
            "no_call_accuracy": r(oc["correct_no_call"], n_nc), "correct_tool_accuracy": r(oc["correct_tool"], n_t),
            "tool_call_precision": r(oc["correct_tool"], called), "tool_call_recall": r(oc["correct_tool"] + oc["wrong_tool"], n_t),
            "false_positive_call_rate": r(oc["unnecessary_call"], n_nc), "false_negative_call_rate": r(oc["missed_call"], n_t),
            "wrong_tool_rate": r(oc["wrong_tool"], n_t), "invalid_output_rate": r(oc["invalid_output"], n),
            "outcomes": {o: oc.get(o, 0) for o in OUTCOMES}}


# ---------------------------------------------------------------- decision rules on stored scores
def rule_score(scores, tool_ids, tau, margin=None):
    """top-1 candidate unless its score is below tau (or its top1-top2 margin below `margin`) -> NO_CALL"""
    if not scores:
        return NO_CALL
    i = int(np.argmax(scores))
    s = sorted(scores, reverse=True)
    m = s[0] - (s[1] if len(s) > 1 else 0.0)
    if s[0] < tau or (margin is not None and m < margin):
        return NO_CALL
    return tool_ids[i]


def fit_threshold(values, decide, examples, grid=None, constraint=None):
    """choose tau maximising joint accuracy of decide(value, tau, i) on dev examples; ties -> the smallest tau.
    constraint(outs, labels) -> bool restricts admissible taus (e.g. a recall floor)."""
    vals = sorted(set(round(float(v), 6) for v in values if v is not None))
    if grid is None:
        qs = np.quantile(vals, np.linspace(0, 1, 201)) if len(vals) > 201 else vals
        grid = [-1e9] + sorted(set(float(q) for q in qs)) + [1e9]
    best = (-1, None, None)
    labels = [e["label"] for e in examples]
    for t in grid:
        outs = [outcome_x(decide(v, t, i), ex) for i, (v, ex) in enumerate(zip(values, examples))]
        if constraint and not constraint(outs, labels):
            continue
        k = sum(map(correct, outs))
        if k > best[0]:
            best = (k, t, outs)
    return best[1]


# ---------------------------------------------------------------- statistics
def paired_bootstrap(a, b, clusters=None, B=4000, seed=0):
    """a, b: per-item 0/1 (or real) scores on the same items; clusters: item -> cluster id (resampled as units).
    Returns mean difference a - b and percentile 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if clusters is None:
        clusters = list(range(len(d)))
    keys = {}
    cid = np.array([keys.setdefault(c, len(keys)) for c in clusters])
    G = len(keys)
    sums = np.bincount(cid, weights=d, minlength=G)
    cnts = np.bincount(cid, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(B, G))
    est = sums[draws].sum(1) / cnts[draws].sum(1)
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(est, 2.5)), 4), round(float(np.percentile(est, 97.5)), 4)],
            "n_items": int(len(d)), "n_clusters": int(G)}


def mcnemar(a, b):
    """exact two-sided McNemar on paired 0/1 vectors"""
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b10 + b01
    if n == 0:
        return {"b10": 0, "b01": 0, "p": 1.0}
    k = min(b10, b01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b10": b10, "b01": b01, "p": round(p, 6)}


def ece_brier(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"ece": round(float(ece), 4), "brier": round(float(((p - y) ** 2).mean()), 4), "n": int(len(p))}


def platt_fit(p, y, iters=2000, lr=0.5):
    """logistic recalibration of logit(p) fitted on dev: returns (a, b) with p' = sigmoid(a * logit(p) + b)"""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p))
    y = np.asarray(y, float)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * float(((q - y) * x).mean()) / max(1.0, float((x * x).mean()) ** 0.5)
        b -= lr * float((q - y).mean())
    return a, b


def platt_apply(p, ab):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(ab[0] * np.log(p / (1 - p)) + ab[1])))


def pct(xs, q):
    return round(float(np.percentile(np.asarray(xs, float), q)), 4) if len(xs) else None
