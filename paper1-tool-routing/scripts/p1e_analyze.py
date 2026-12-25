"""Paper 1 / P1-E analysis (CPU). Fits every threshold, gate and selection on P1-E DEV only; evaluates on dev, or (after
the D-070 protocol freeze) once on the sealed confirmation outputs.

  python paper1-tool-routing/scripts/p1e_analyze.py --split dev      -> results/paper1_runs/p1e/analysis_dev.json
  python paper1-tool-routing/scripts/p1e_analyze.py --split confirm  -> results/paper1_runs/p1e/analysis_confirm.json
Confirm mode refuses to run unless results/P1E_protocol_freeze.json exists, every sealed file matches the sha256 recorded
at collection, and the dev-fitted selections recomputed here equal the frozen ones.
Sections: E1 NO_CALL calibration, E2 interface factors, E3 position, E4 hybrid routing (incl. registry size), E5 cross
domain, latency / cost. Model keys: "1.5b" (window outputs), "7b" (shared-service outputs).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import evalx as X  # noqa: E402
from routing.baselines import SupervisedRouter  # noqa: E402
from routing.core import NO_CALL  # noqa: E402

RUNS = ROOT / "results/paper1_runs/p1e"
DIRS = {"1.5b": RUNS / "w1", "7b": RUNS / "shared7b"}
LLMI = ROOT / "data/processed/paper1/bench_e/llm"
FREEZE = ROOT / "results/P1E_protocol_freeze.json"
CONDS = ["R_id", "R_id_nc", "R_name", "RJ_name", "N_name", "N_id", "N_name_nc"]
# measured single-query bge-m3 request embedding on CPU (4 threads, node CPU, 100 queries; scripts/gpu/embed_latency_cpu.py)
EMB_Q = {"p50_s": 0.0686, "p95_s": 0.0886, "p99_s": 0.1186, "mean_s": 0.0711, "threads": 4}
GPU_USD_H, CPU_USD_H = 0.30, 0.04          # illustrative prices (not quotes): one RTX 3090-class GPU, one vCPU
SEL_CONDS = ["R_id", "N_name"]             # conditions with retrieval / position / scale outputs


# ------------------------------------------------------------------ loading
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_items():
    items = {}
    for s in ("main", "scale", "rot", "ret_bm25", "ret_emb", "latency"):
        p = LLMI / f"{s}.jsonl"
        if p.exists():
            for l in open(p):
                e = json.loads(l)
                items.setdefault(e["id"], e)
    return items


def load_runs(split_class, verify):
    """llm[(model, suite, cond)] -> {item_id: row}; cpu[router] -> {item_id: row}"""
    llm, cpu = {}, {}
    for model, d in DIRS.items():
        base = d / "sealed" if split_class == "confirm" else d
        seal = json.loads((d / "sealed/SEALED.json").read_text()) if (d / "sealed/SEALED.json").exists() else {}
        for p in glob.glob(str(base / f"*.{split_class}.jsonl")):
            name = Path(p).name
            if split_class == "confirm" and verify:
                assert name in seal and seal[name]["sha256"] == sha(p), f"sealed file changed or unregistered: {name}"
            suite, cond = name.split(".")[:2]
            llm[(model, suite, cond)] = {r["id"]: r for r in map(json.loads, open(p))}
    d = RUNS / "cpu"
    seal = json.loads((d / "sealed/SEALED.json").read_text()) if (d / "sealed/SEALED.json").exists() else {}
    base = d / "sealed" if split_class == "confirm" else d
    for p in glob.glob(str(base / f"*.{split_class}.jsonl")):
        name = Path(p).name
        if split_class == "confirm" and verify:
            assert seal.get(name, {}).get("sha256") == sha(p), f"sealed CPU file changed: {name}"
        cpu[name.split(".")[0]] = {r["id"]: r for r in map(json.loads, open(p))}
    return llm, cpu


# ------------------------------------------------------------------ per-item decisions
def top_stats(r):
    s = sorted(r["scores"], reverse=True)
    return s[0], s[0] - (s[1] if len(s) > 1 else 0.0), r["tool_ids"][int(np.argmax(r["scores"]))]


def llm_decide(row, method, tau=None):
    if row is None or row.get("outcome") == "skipped":
        return None
    forced = row.get("forced")
    if forced in (None, "INVALID"):
        forced = row["pred"] if row["pred"] not in (NO_CALL, "INVALID") else None
    if method == "greedy":
        return row["pred"]
    pc, pn = row.get("p_call") or 0.0, row.get("p_nc") or 0.0
    if method == "constrained":
        return forced if (forced and pc >= pn) else NO_CALL
    if method == "thr":
        return forced if (forced and pc >= tau) else NO_CALL
    raise ValueError(method)


class Ctx:
    def __init__(self, split, verify=True):
        self.split = split
        self.sc = "confirm" if split == "confirm" else "dev"
        self.items = load_items()
        self.llm, self.cpu = load_runs(self.sc, verify)
        self.dev_llm, self.dev_cpu = (self.llm, self.cpu) if self.sc == "dev" else load_runs("dev", False)
        es, xs = ("e_dev", "x_dev") if self.sc == "dev" else ("e_confirm", "x_confirm")
        main = [e for e in self.items.values() if e.get("variant") == "default" and e["track"] != "scale"]
        self.sets = {"core": [e for e in main if e["split"] == es and e["track"] in X.CORE],
                     "provisional": [e for e in main if e["split"] == es and e["track"] in X.PROVISIONAL],
                     "ambiguous": [e for e in main if e["split"] == es and e["track"] == "ambiguous"],
                     "xdomain": [e for e in main if e["split"] == xs]}
        self.dev_core = [e for e in main if e["split"] == "e_dev" and e["track"] in X.CORE]
        self.main = main
        self.es = es
        self.scale = [e for e in self.items.values() if e["track"] == "scale" and e.get("variant") == "default" and e["split"] == es]
        self.dev_scale = [e for e in self.items.values() if e["track"] == "scale" and e.get("variant") == "default" and e["split"] == "e_dev"]

    def row(self, model, suite, cond, iid, dev=False):
        return (self.dev_llm if dev else self.llm).get((model, suite, cond), {}).get(iid)


def evaluate(preds, exs, extra=None):
    outs = [X.outcome_x(p if p is not None else "INVALID", e) for p, e in zip(preds, exs)]
    m = X.summarize(outs, [e["label"] for e in exs])
    m["_correct"] = [int(X.correct(o)) for o in outs]
    if extra:
        m.update(extra)
    return m


def strip(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


def by_track(preds, exs):
    out = {}
    for t in sorted({e["track"] for e in exs}):
        idx = [i for i, e in enumerate(exs) if e["track"] == t]
        out[t] = strip(evaluate([preds[i] for i in idx], [exs[i] for i in idx]))
    return out


# ------------------------------------------------------------------ E1: NO_CALL calibration (fit on dev)
def fit_e1(C):
    """thresholds for every method, fitted on dev core; returns params dict"""
    P = {"llm_tau": {}, "llm_tau_rc": {}, "cpu_tau": {}, "cpu_margin": {}, "gate_tau": {}, "lr_gate": {}, "platt": {}, "_lr_cv": {}}
    dev = C.dev_core
    for cond in CONDS:
        rows = [C.row("1.5b", "main", cond, e["id"], dev=True) for e in dev]
        if any(r is None for r in rows):
            continue
        vals = [r["p_call"] for r in rows]
        P["llm_tau"][cond] = X.fit_threshold(vals, lambda v, t, i: llm_decide(rows[i], "thr", t), dev)
        gre = [X.outcome_x(r["pred"], e) for r, e in zip(rows, dev)]
        base_rec = X.summarize(gre, [e["label"] for e in dev])["tool_call_recall"]
        P["llm_tau_rc"][cond] = X.fit_threshold(vals, lambda v, t, i: llm_decide(rows[i], "thr", t), dev,
                                                constraint=lambda o, l: X.summarize(o, l)["tool_call_recall"] >= base_rec - 0.03)
        P["platt"][cond] = X.platt_fit(vals, [e["label"] == "tool" for e in dev])
    for router in ("bm25", "embedding", "keyword"):
        rows = [C.dev_cpu[router][e["id"]] for e in dev]
        st = [top_stats(r) for r in rows]
        P["cpu_tau"][router] = X.fit_threshold([s[0] for s in st], lambda v, t, i: X.rule_score(rows[i]["scores"], rows[i]["tool_ids"], t), dev)
        best = (-1, None)
        for mu in sorted(set(np.quantile([s[1] for s in st], np.linspace(0, 0.9, 19)))):
            t = X.fit_threshold([s[0] for s in st], lambda v, t, i: X.rule_score(rows[i]["scores"], rows[i]["tool_ids"], t, margin=mu), dev)
            k = sum(X.correct(X.outcome_x(X.rule_score(r["scores"], r["tool_ids"], t, margin=mu), e)) for r, e in zip(rows, dev))
            if k > best[0]:
                best = (k, (t, float(mu)))
        P["cpu_margin"][router] = best[1]
    rows = [C.dev_cpu["supervised_lr_emb"][e["id"]] for e in dev]
    P["cpu_tau"]["supervised_lr_emb"] = X.fit_threshold([r["p_call"] for r in rows], lambda v, t, i: (
        rows[i]["tool_ids"][int(np.argmax(rows[i]["scores"]))] if v >= t else NO_CALL), dev)
    # two-stage: CPU gate decides call / no call, the LLM's forced choice selects the tool
    for cond in SEL_CONDS + ["R_name", "RJ_name"]:
        lrows = [C.row("1.5b", "main", cond, e["id"], dev=True) for e in dev]
        if any(r is None for r in lrows):
            continue
        for g in ("bm25", "embedding", "supervised_lr_emb"):
            gv = [gate_value(C, g, e["id"], dev=True) for e in dev]
            P["gate_tau"][f"{g}>{cond}"] = X.fit_threshold(gv, lambda v, t, i: (forced_of(lrows[i]) if v >= t else NO_CALL), dev)
        F = np.array([lr_feats(C, e["id"], cond, dev=True) for e in dev])
        y = np.array([1.0 if e["label"] == "tool" else 0.0 for e in dev])
        w, mu, sd = SupervisedRouter._lr(F, y)
        P["lr_gate"][cond] = {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}
        gv = [lr_score(P["lr_gate"][cond], f) for f in F]
        P["gate_tau"][f"lr>{cond}"] = X.fit_threshold(gv, lambda v, t, i: (forced_of(lrows[i]) if v >= t else NO_CALL), dev)
        # 5-fold cross-fitted dev predictions (the in-sample LR gate would be optimistic on dev)
        fold = np.array([int(hashlib.sha256(e["id"].encode()).hexdigest()[:6], 16) % 5 for e in dev])
        cv = {}
        for f_ in range(5):
            tr, te = fold != f_, fold == f_
            w_, mu_, sd_ = SupervisedRouter._lr(F[tr], y[tr])
            pp = {"w": w_.tolist(), "mu": mu_.tolist(), "sd": sd_.tolist()}
            dtr = [e for e, m in zip(dev, tr) if m]
            ltr = [r for r, m in zip(lrows, tr) if m]
            g_tr = [lr_score(pp, f) for f, m in zip(F, tr) if m]
            t_ = X.fit_threshold(g_tr, lambda v, t, i: (forced_of(ltr[i]) if v >= t else NO_CALL), dtr)
            for i in np.where(te)[0]:
                cv[dev[i]["id"]] = forced_of(lrows[i]) if lr_score(pp, F[i]) >= t_ else NO_CALL
        P["_lr_cv"][cond] = cv
    return P


def public(P):
    return json.loads(json.dumps({k: v for k, v in P.items() if not k.startswith("_")}, default=float))


def forced_of(row):
    f = row.get("forced")
    return f if f not in (None, "INVALID") else (row["pred"] if row["pred"] not in (NO_CALL, "INVALID") else NO_CALL)


def gate_value(C, g, iid, dev=False):
    r = (C.dev_cpu if dev else C.cpu)[g][iid]
    return r["p_call"] if g == "supervised_lr_emb" else max(r["scores"])


def lr_feats(C, iid, cond, dev=False):
    cp = C.dev_cpu if dev else C.cpu
    b, e = top_stats(cp["bm25"][iid]), top_stats(cp["embedding"][iid])
    pc = min(max(C.row("1.5b", "main", cond, iid, dev=dev)["p_call"] or 0.0, 1e-6), 1 - 1e-6)
    return [1.0, math.log(pc / (1 - pc)), b[0], b[1], e[0], e[1], math.log(len(cp["bm25"][iid]["scores"]))]


def lr_score(p, f):
    z = (np.array(f) - np.array(p["mu"])) / np.array(p["sd"]) @ np.array(p["w"])
    return float(1 / (1 + math.exp(-max(-30, min(30, z)))))


def e1_methods(C, P, exs):
    """method name -> predictions on exs (list); every threshold from P (dev-fitted)"""
    M = {}
    for cond in CONDS:
        rows = [C.row("1.5b", "main", cond, e["id"]) for e in exs]
        if any(r is None for r in rows):
            continue
        M[f"1.5b:{cond}:greedy"] = [llm_decide(r, "greedy") for r in rows]
        M[f"1.5b:{cond}:constrained"] = [llm_decide(r, "constrained") for r in rows]
        if cond in P["llm_tau"]:
            M[f"1.5b:{cond}:thr"] = [llm_decide(r, "thr", P["llm_tau"][cond]) for r in rows]
            M[f"1.5b:{cond}:thr_rc"] = [llm_decide(r, "thr", P["llm_tau_rc"][cond]) for r in rows]
    for router in ("bm25", "embedding", "keyword"):
        rows = [C.cpu[router][e["id"]] for e in exs]
        M[f"cpu:{router}:thr"] = [X.rule_score(r["scores"], r["tool_ids"], P["cpu_tau"][router]) for r in rows]
        t, mu = P["cpu_margin"][router]
        M[f"cpu:{router}:margin"] = [X.rule_score(r["scores"], r["tool_ids"], t, margin=mu) for r in rows]
    rows = [C.cpu["supervised_lr_emb"][e["id"]] for e in exs]
    M["cpu:supervised_lr_emb:thr"] = [r["tool_ids"][int(np.argmax(r["scores"]))] if r["p_call"] >= P["cpu_tau"]["supervised_lr_emb"] else NO_CALL for r in rows]
    for key, tau in P["gate_tau"].items():
        g, cond = key.split(">")
        lrows = [C.row("1.5b", "main", cond, e["id"]) for e in exs]
        if g == "lr":
            gv = [lr_score(P["lr_gate"][cond], lr_feats(C, e["id"], cond)) for e in exs]
        else:
            gv = [gate_value(C, g, e["id"]) for e in exs]
        M[f"2stage:{g}>{cond}"] = [forced_of(r) if v >= tau else NO_CALL for r, v in zip(lrows, gv)]
        if g == "lr" and C.sc == "dev" and all(e["id"] in P["_lr_cv"].get(cond, {}) for e in exs):
            M[f"2stage:{g}>{cond}"] = [P["_lr_cv"][cond][e["id"]] for e in exs]      # cross-fitted on dev
    for k in ("7b",):
        rows = [C.row(k, "main", "R_id", e["id"]) for e in exs]
        if all(r is not None for r in rows):
            M["7b:R_id:greedy"] = [llm_decide(r, "greedy") for r in rows]
    return M


def e1(C, P):
    out = {"methods": {}, "calibration": {}, "pr_curves": {}}
    for name, exs in C.sets.items():
        if not exs:
            continue
        M = e1_methods(C, P, exs)
        for m, preds in M.items():
            ev = evaluate(preds, exs)
            d = out["methods"].setdefault(m, {})
            d[name] = strip(ev)
            if name == "core":
                d["_correct"] = ev["_correct"]
                d["core_by_track"] = by_track(preds, exs)
    core = C.sets["core"]
    y = [e["label"] == "tool" for e in core]
    for cond in CONDS:
        rows = [C.row("1.5b", "main", cond, e["id"]) for e in core]
        if any(r is None for r in rows):
            continue
        pc = [r["p_call"] or 0.0 for r in rows]
        out["calibration"][cond] = {"raw": X.ece_brier(pc, y), "platt_dev_fit": X.ece_brier(X.platt_apply(pc, P["platt"][cond]), y)}
        curve = []
        for t in [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999, 1.01]:
            m = X.summarize([X.outcome_x(llm_decide(r, "thr", t), e) for r, e in zip(rows, core)], [e["label"] for e in core])
            curve.append({"tau": t, "recall": m["tool_call_recall"], "no_call_acc": m["no_call_accuracy"], "joint": m["joint_accuracy"],
                          "precision": m["tool_call_precision"], "fp_rate": m["false_positive_call_rate"], "correct_tool": m["correct_tool_accuracy"]})
        out["pr_curves"][f"1.5b:{cond}:p_call"] = curve
    for router in ("bm25", "embedding"):
        rows = [C.cpu[router][e["id"]] for e in core]
        s1 = [top_stats(r)[0] for r in rows]
        curve = []
        for q in np.linspace(0, 1, 21):
            t = float(np.quantile(s1, q)) if q < 1 else 1e9
            m = X.summarize([X.outcome_x(X.rule_score(r["scores"], r["tool_ids"], t), e) for r, e in zip(rows, core)], [e["label"] for e in core])
            curve.append({"tau": t, "recall": m["tool_call_recall"], "no_call_acc": m["no_call_accuracy"], "joint": m["joint_accuracy"],
                          "precision": m["tool_call_precision"], "fp_rate": m["false_positive_call_rate"], "correct_tool": m["correct_tool_accuracy"]})
        out["pr_curves"][f"cpu:{router}:max_score"] = curve
    return out


# ------------------------------------------------------------------ E2: interface factors
CONTRASTS = [("1.5b:N_name:greedy", "1.5b:R_id:greedy", "total native vs routing (greedy)"),
             ("1.5b:R_name:greedy", "1.5b:R_id:greedy", "identifier: name vs opaque id (routing list)"),
             ("1.5b:RJ_name:greedy", "1.5b:R_name:greedy", "schema rendering: JSON vs bullet list (names)"),
             ("1.5b:N_name:greedy", "1.5b:RJ_name:greedy", "chat-template tools + <tool_call> output vs routing JSON (names)"),
             ("1.5b:N_id:greedy", "1.5b:N_name:greedy", "identifier inside native: opaque id vs name"),
             ("1.5b:R_id:constrained", "1.5b:R_id:greedy", "constrained vs unconstrained (routing, ids)"),
             ("1.5b:N_name:constrained", "1.5b:N_name:greedy", "constrained vs unconstrained (native)"),
             ("1.5b:R_id_nc:greedy", "1.5b:R_id:greedy", "explicit NO_CALL instruction (routing)"),
             ("1.5b:N_name_nc:greedy", "1.5b:N_name:greedy", "explicit NO_CALL instruction (native)")]


def e2(C, E1):
    core = C.sets["core"]
    out = {"conditions": {}, "contrasts": []}
    for cond in CONDS:
        rows = [C.row("1.5b", "main", cond, e["id"]) for e in core]
        if any(r is None for r in rows):
            continue
        tool = [(r, e) for r, e in zip(rows, core) if e["label"] == "tool"]
        nc = [(r, e) for r, e in zip(rows, core) if e["label"] == "no_call"]
        out["conditions"][cond] = {
            "greedy": {k: E1["methods"][f"1.5b:{cond}:greedy"]["core"][k] for k in ("joint_accuracy", "no_call_accuracy", "correct_tool_accuracy", "wrong_tool_rate", "invalid_output_rate", "false_positive_call_rate")},
            "forced_selection_accuracy_tool_items": round(sum(forced_of(r) in e["gold"] for r, e in tool) / len(tool), 4),
            "mean_p_call_tool_items": round(float(np.mean([r["p_call"] or 0 for r, _ in tool])), 4),
            "mean_p_call_no_call_items": round(float(np.mean([r["p_call"] or 0 for r, _ in nc])), 4),
            "auroc_p_call": auroc([r["p_call"] or 0 for r, _ in tool], [r["p_call"] or 0 for r, _ in nc]),
            "mean_prompt_tokens": round(float(np.mean([r["n_prompt"] for r in rows])), 1),
            "mean_output_tokens_greedy_capped": round(float(np.mean([r["n_out"] for r in rows])), 1)}
    clusters = [e["provenance"]["pid"] for e in core]
    for a, b, what in CONTRASTS:
        if a in E1["methods"] and b in E1["methods"]:
            ca, cb = E1["methods"][a]["_correct"], E1["methods"][b]["_correct"]
            out["contrasts"].append({"a": a, "b": b, "what": what, **X.paired_bootstrap(ca, cb, clusters), "mcnemar": X.mcnemar(ca, cb)})
    return out


def auroc(pos, neg):
    if not pos or not neg:
        return None
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    r, ranks, i = 0.0, {}, 0
    while i < len(s):
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    rp = sum(ranks[k] for k, (_, lab) in enumerate(s) if lab == 1)
    return round((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)


# ------------------------------------------------------------------ E3: position
def e3(C, P):
    out = {}
    split = "e_dev" if C.sc == "dev" else "e_confirm"
    rot = [e for e in C.items.values() if e.get("base_id") and e["track"] in ("std", "similar", "lex_low", "nc_irrelevant", "nc_removed")
           and e["split"] == split and str(e.get("variant", "")).startswith(("rot", "reversed", "bm25_ranked", "original"))]
    bases = sorted({e["base_id"] for e in rot})
    byb = collections.defaultdict(dict)
    for e in rot:
        byb[e["base_id"]][e["variant"]] = e
    specs = [("1.5b", "R_id", "greedy", "rot"), ("1.5b", "R_id", "constrained", "rot"), ("1.5b", "R_id", "thr", "rot"),
             ("1.5b", "N_name", "greedy", "rot"), ("1.5b", "N_name", "constrained", "rot"), ("1.5b", "N_name", "thr", "rot"),
             ("1.5b", "R_id_pn", "greedy", "rot_pn"), ("1.5b", "R_id_pn", "constrained", "rot_pn"),
             ("7b", "R_id", "greedy", "rot")]                      # 7B: descriptive only (never selected)
    for model, cond, meth, suite in specs:
        tau = P["llm_tau"].get(cond, 0.5)
        dec = {}
        for b in bases:
            for v, e in byb[b].items():
                r = C.row(model, suite, cond, e["id"])
                if r is not None:
                    dec[(b, v)] = (llm_decide(r, meth, tau), e)
        if not dec:
            continue
        res = {"per_position": {}, "nc_fp_per_rotation": {}}
        tool_b = [b for b in bases if byb[b]["rot0"]["label"] == "tool"]
        nc_b = [b for b in bases if byb[b]["rot0"]["label"] == "no_call"]
        cor = {}
        for r_ in range(10):
            v = f"rot{r_}"
            c = [X.correct(X.outcome_x(dec[(b, v)][0], dec[(b, v)][1])) for b in tool_b if (b, v) in dec]
            cor[r_] = c
            res["per_position"][r_] = round(float(np.mean(c)), 4) if c else None
            fp = [dec[(b, v)][0] != NO_CALL for b in nc_b if (b, v) in dec]
            res["nc_fp_per_rotation"][r_] = round(float(np.mean(fp)), 4) if fp else None
        pp = [x for x in res["per_position"].values() if x is not None]
        if len(pp) < 10:
            continue
        res["tool_avg"] = round(float(np.mean(pp)), 4)
        res["tool_worst"] = min(pp)
        res["first_minus_last"] = round(res["per_position"][0] - res["per_position"][9], 4)
        res["sd_across_positions"] = round(float(np.std(pp)), 4)
        res["nc_avg_correct"] = round(1 - float(np.mean([x for x in res["nc_fp_per_rotation"].values()])), 4)
        allc = [X.correct(X.outcome_x(dec[(b, f"rot{r_}")][0], dec[(b, f"rot{r_}")][1])) for b in bases for r_ in range(10)]
        res["all_avg_joint"] = round(float(np.mean(allc)), 4)
        res["decision_consistency"] = round(float(np.mean([len({dec[(b, f"rot{r_}")][0] for r_ in range(10)}) == 1 for b in bases])), 4)
        res["n_bases"] = {"tool": len(tool_b), "no_call": len(nc_b)}
        res["_tool_correct_by_pos"] = {r_: cor[r_] for r_ in range(10)}
        res["_tool_bases"] = tool_b
        for v in ("original", "reversed", "bm25_ranked"):
            if all((b, v) in dec for b in bases):
                cc = [X.correct(X.outcome_x(dec[(b, v)][0], dec[(b, v)][1])) for b in bases]
                ct = [X.correct(X.outcome_x(dec[(b, v)][0], dec[(b, v)][1])) for b in tool_b]
                res[v] = {"all_joint": round(float(np.mean(cc)), 4), "tool_acc": round(float(np.mean(ct)), 4)}
                if v == "bm25_ranked":
                    pos = [byb[b][v]["gold_pos"] for b in tool_b]
                    res[v]["gold_pos_hist"] = dict(collections.Counter(pos))
                    res[v]["position_matched_expectation"] = round(float(np.mean([res["per_position"][p] for p in pos])), 4)
        # permutation voting: m rotations evenly spaced from start s, majority decision (tie -> earliest)
        for m in (2, 5, 10):
            step = 10 // m
            accs, cost = [], m
            for s in range(10):
                vs = [f"rot{(s + j * step) % 10}" for j in range(m)]
                cc = []
                for b in bases:
                    ds = [dec[(b, v)][0] for v in vs]
                    cnt = collections.Counter(ds)
                    top = max(cnt.values())
                    pick = next(d for d in ds if cnt[d] == top)
                    cc.append((b, X.correct(X.outcome_x(pick, dec[(b, vs[0])][1]))))
                accs.append(cc)
            # position of the gold in the FIRST voted order is s for tool items -> worst start = worst position
            tset = set(tool_b)
            per_start = [round(float(np.mean([c for b, c in cc if b in tset])), 4) for cc in accs]
            res[f"_vote{m}_tool"] = {s_: [c for b, c in accs[s_] if b in tset] for s_ in range(10)}
            res[f"vote{m}"] = {"tool_per_start": per_start, "tool_avg": round(float(np.mean(per_start)), 4), "tool_worst": min(per_start),
                               "first_minus_last": round(per_start[0] - per_start[9], 4),
                               "all_avg_joint": round(float(np.mean([c for cc in accs for _, c in cc])), 4), "llm_calls_per_request": cost}
        out[f"{cond}:{meth}" if model == "1.5b" else f"7b:{cond}:{meth}"] = res
    return out


# ------------------------------------------------------------------ E4: hybrid routing
def ret_row(C, model, retr, cond, ex, k, dev=False):
    """LLM row on the retrieval top-k subset of ex (k = 'full' -> the full candidate set)"""
    if k == "full" or k >= ex["k"]:
        suite = "main" if ex["track"] != "scale" else "scale"
        return C.row(model, suite, cond, ex["id"], dev=dev)
    return C.row(model, f"ret_{retr}", cond, f"{ex['id']}::ret_{retr}_{k}", dev=dev)


def lat_table(C):
    """single-stream latency samples (s) per (model, cond, k)"""
    T = collections.defaultdict(list)
    for (model, suite, cond), rows in C.dev_llm.items():
        if suite != "latency":
            continue
        for r in rows.values():
            if r.get("latency_a") is not None and r.get("outcome") != "skipped":
                T[(model, cond, r["k"])].append(r["latency_a"])
    return T


def lat_sample(T, model, cond, k, key):
    ks = sorted({kk for (m, c, kk) in T if m == model and c == cond})
    if not ks:
        return None
    kb = min(ks, key=lambda x: abs(math.log(x) - math.log(max(k, 1))))
    xs = T[(model, cond, kb)]
    return xs[int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(xs)]


def gpu_seconds(model, n_prompt, n_out, two_requests):
    """illustrative GPU-seconds per call from measured batch throughput (see p1e_analyze.cost_model)"""
    c = COST[model]
    return (n_prompt * c["s_per_prompt_token"] + n_out * c["s_per_out_token"]) * (1.15 if two_requests else 1.0)


COST = {}


def cost_model(C):
    """per-token GPU-seconds, from the measured batch runs (1.5B: P1-E window; 7B: P1-C shared-service run at 8
    workers, 8.66 req/s, mean prompt 550 tokens -> an upper bound on a dedicated server's cost)"""
    rows = list(C.dev_llm.get(("1.5b", "main", "R_id"), {}).values())
    meta = json.loads((DIRS["1.5b"] / "main.meta.json").read_text()) if (DIRS["1.5b"] / "main.meta.json").exists() else None
    if meta and rows:
        allrows = [r for (m, s, c), rr in C.dev_llm.items() if m == "1.5b" and s == "main" for r in rr.values()]
        # wall time of the main job covers dev + confirm rows of all conditions; tokens scale by the dev share
        ntok = sum(r.get("n_prompt", 0) for r in allrows) / max(1, len(allrows))
        s_per_row = meta["wall_s"] / meta["n_rows"]
        COST["1.5b"] = {"s_per_prompt_token": s_per_row / ntok, "s_per_out_token": 0.0, "basis": f"main job {meta['n_rows']} rows (A+B) in {meta['wall_s']} s, mean prompt {ntok:.0f} tokens"}
    COST["7b"] = {"s_per_prompt_token": (1 / 8.66) / 550, "s_per_out_token": 0.0, "basis": "P1-C shared-service run: 8,000 requests, 8 workers, 8.66 req/s, mean prompt 550 tokens"}
    return COST


def item_arrays(C, exs, dev=False):
    """per-item quantities for vectorised gate search"""
    cp = C.dev_cpu if dev else C.cpu
    A = {"s1": [], "mg": [], "top1_ok": [], "nc_ok": [], "cpu_s": []}
    for e in exs:
        r = cp["bm25"][e["id"]]
        s1, mg, t1 = top_stats(r)
        A["s1"].append(s1)
        A["mg"].append(mg)
        A["top1_ok"].append(X.correct(X.outcome_x(t1, e)))
        A["nc_ok"].append(X.correct(X.outcome_x(NO_CALL, e)))
        A["cpu_s"].append(r["cpu_s"])
    return {k: np.array(v, float) for k, v in A.items()}


def fallback_arrays(C, exs, model, cond, method, k, tau, retr="bm25", dev=False):
    ok, gs, lat, dec, ntok = [], [], [], [], []
    T = LAT
    for e in exs:
        r = ret_row(C, model, retr, cond, e, k, dev=dev)
        if r is None:
            return None
        d = llm_decide(r, method, tau)
        dec.append(d)
        ok.append(X.correct(X.outcome_x(d if d is not None else "INVALID", e)))
        two = method != "greedy"
        gs.append(gpu_seconds(model, r.get("n_prompt", 0), r.get("n_out", 0), two))
        kk = e["k"] if (k == "full" or k >= e["k"]) else k
        lc = "R_id" if model == "7b" else ("N_name" if cond.startswith("N_") else "R_id")   # measured single-stream conditions
        ls = lat_sample(T, model, lc, kk, e["id"] + model)
        lat.append((ls or 0.0) * (1.1 if two else 1.0))
        ntok.append(r.get("n_prompt", 0))
    conf = []
    for e in exs:
        r = ret_row(C, model, retr, cond, e, k, dev=dev)
        pc = r.get("p_call") or 0.0
        conf.append(max(pc, 1 - pc))
    return {"ok": np.array(ok, float), "gpu_s": np.array(gs), "lat": np.array(lat), "dec": dec, "tok": np.array(ntok, float),
            "conf": np.array(conf)}


LAT = {}


def hybrid_search(C, exs, dev_exs, P, label):
    """grid over BM25 gates (tau_lo, tau_hi, mu) and fallbacks on DEV; returns candidate configurations with dev scores"""
    Ad = item_arrays(C, dev_exs, dev=True)
    qs = lambda v, a, b, n: sorted(set(float(x) for x in np.quantile(v, np.linspace(a, b, n))))  # noqa: E731
    lo_grid = [-1.0] + qs(Ad["s1"], 0.0, 0.5, 11)
    hi_grid = qs(Ad["s1"], 0.3, 1.0, 15) + [1e9]
    mu_grid = [0.0] + qs(Ad["mg"], 0.1, 0.9, 9)
    fbs = []
    ks = ["full", 3, 5] if label == "core" else ["full", 3, 5, 10, 20]
    for model, conds in (("1.5b", SEL_CONDS + ["N_name_nc", "R_name"]), ("7b", ["R_id"])):
        for cond in conds:
            for k in ks:
                if model == "1.5b" and cond not in SEL_CONDS and k != "full":
                    continue
                for method in (("greedy",) if model == "7b" else ("greedy", "thr")):
                    tau = P["llm_tau"].get(cond, 0.5) if method == "thr" else None
                    if model == "1.5b" and method == "thr" and k != "full":
                        tau = P.get("ret_tau", {}).get(f"{cond}:{k}", tau)
                    fd = fallback_arrays(C, dev_exs, model, cond, method, k, tau, dev=True)
                    if fd is not None:
                        fbs.append(((model, cond, method, k, tau), fd))
    cfgs = []
    n = len(dev_exs)
    for fb, fd in fbs:
        for lo in lo_grid:
            m_nc = Ad["s1"] < lo
            for hi in hi_grid:
                for mu in mu_grid:
                    m_dir = (~m_nc) & (Ad["s1"] >= hi) & (Ad["mg"] >= mu)
                    esc = ~(m_nc | m_dir)
                    acc = (m_nc * Ad["nc_ok"] + m_dir * Ad["top1_ok"] + esc * fd["ok"]).sum() / n
                    cost = (Ad["cpu_s"].sum() * CPU_USD_H + (esc * fd["gpu_s"]).sum() * GPU_USD_H) / 3600 / n * 1000
                    cfgs.append({"kind": "gate", "fallback": fb, "lo": lo, "hi": hi, "mu": mu, "dev_acc": float(acc),
                                 "dev_esc": float(esc.mean()), "dev_7b": float(esc.mean()) if fb[0] == "7b" else 0.0, "dev_cost": float(cost)})
    # three-stage: BM25 gate -> 1.5B (accept if confident) -> 7B
    f7 = {k: fd for (fb, fd) in fbs if fb[0] == "7b" for k in [fb[3]]}
    for fb, fd in fbs:
        if fb[0] != "1.5b" or fb[3] not in f7:
            continue
        g7 = f7[fb[3]]
        for alpha in (0.6, 0.8, 0.9, 0.95, 0.99, 0.999):
            acc15 = fd["conf"] >= alpha
            for lo in lo_grid[::2]:
                m_nc = Ad["s1"] < lo
                for hi in hi_grid[::2]:
                    for mu in mu_grid[::3]:
                        m_dir = (~m_nc) & (Ad["s1"] >= hi) & (Ad["mg"] >= mu)
                        esc = ~(m_nc | m_dir)
                        e15 = esc & acc15
                        e7 = esc & ~acc15
                        acc = (m_nc * Ad["nc_ok"] + m_dir * Ad["top1_ok"] + e15 * fd["ok"] + e7 * g7["ok"]).sum() / n
                        cost = (Ad["cpu_s"].sum() * CPU_USD_H + ((esc * fd["gpu_s"]).sum() + (e7 * g7["gpu_s"]).sum()) * GPU_USD_H) / 3600 / n * 1000
                        cfgs.append({"kind": "3stage", "fallback": fb, "fallback7": ("7b", "R_id", "greedy", fb[3], None), "alpha": alpha,
                                     "lo": lo, "hi": hi, "mu": mu, "dev_acc": float(acc), "dev_esc": float(esc.mean()),
                                     "dev_7b": float(e7.mean()), "dev_cost": float(cost)})
    return cfgs


def apply_cfg(C, cfg, exs, dev=False):
    A = item_arrays(C, exs, dev=dev)
    fb = cfg["fallback"]
    fd = fallback_arrays(C, exs, fb[0], fb[1], fb[2], fb[3], fb[4], dev=dev)
    if fd is None:   # cross-domain items have no retrieval-subset outputs: fall back on the full set (disclosed)
        fd = fallback_arrays(C, exs, fb[0], fb[1], fb[2], "full", fb[4], dev=dev)
        if fd is None:
            return None
    m_nc = A["s1"] < cfg["lo"]
    m_dir = (~m_nc) & (A["s1"] >= cfg["hi"]) & (A["mg"] >= cfg["mu"])
    esc = ~(m_nc | m_dir)
    preds, lat, gsec, n15, n7 = [], [], [], 0, 0
    g7 = None
    if cfg["kind"] == "3stage":
        f7 = cfg["fallback7"]
        g7 = fallback_arrays(C, exs, f7[0], f7[1], f7[2], f7[3], None, dev=dev) or fallback_arrays(C, exs, f7[0], f7[1], f7[2], "full", None, dev=dev)
    for i, e in enumerate(exs):
        r = C.cpu["bm25"][e["id"]] if not dev else C.dev_cpu["bm25"][e["id"]]
        t1 = top_stats(r)[2]
        L = A["cpu_s"][i]
        G = 0.0
        if m_nc[i]:
            p = NO_CALL
        elif m_dir[i]:
            p = t1
        else:
            p = fd["dec"][i]
            L += fd["lat"][i]
            G += fd["gpu_s"][i]
            if fb[0] == "7b":
                n7 += 1
            else:
                n15 += 1
            if g7 is not None and fd["conf"][i] < cfg["alpha"]:
                p = g7["dec"][i]
                L += g7["lat"][i]
                G += g7["gpu_s"][i]
                n7 += 1
        preds.append(p)
        lat.append(L)
        gsec.append(G)
    ev = evaluate(preds, exs)
    n = len(exs)
    ev.update({"direct_coverage": round(float(m_dir.mean() + m_nc.mean()), 4), "direct_no_call": round(float(m_nc.mean()), 4),
               "llm_fallback_rate": round(float(esc.mean()), 4), "rate_1p5b": round(n15 / n, 4), "rate_7b": round(n7 / n, 4),
               "latency_p50_ms": round(1000 * X.pct(lat, 50), 2), "latency_p95_ms": round(1000 * X.pct(lat, 95), 2),
               "latency_p99_ms": round(1000 * X.pct(lat, 99), 2),
               "gpu_s_per_1k": round(1000 * float(np.mean(gsec)), 3), "cpu_s_per_1k": round(1000 * float(A["cpu_s"].mean()), 4),
               "usd_per_1k_illustrative": round(1000 * (float(np.mean(gsec)) * GPU_USD_H + float(A["cpu_s"].mean()) * CPU_USD_H) / 3600, 5),
               "retrieval_recall_escalated": None})
    return ev


def fixed_pipelines(C, exs, P, ks, dev=False):
    """ungated pipelines: retrieval top-k -> LLM (and the full set), plus CPU-only thresholds"""
    out = {}
    for model, conds in (("1.5b", SEL_CONDS + ["N_name_nc", "R_name"]), ("7b", ["R_id"])):
        for cond in conds:
            for retr in ("bm25", "emb"):
                for k in ks:
                    if (k == "full" and retr == "emb") or (model == "1.5b" and cond not in SEL_CONDS and k != "full"):
                        continue
                    for method in (("greedy",) if model == "7b" else ("greedy", "thr")):
                        tau = P["llm_tau"].get(cond) if method == "thr" else None
                        if method == "thr" and k != "full":
                            tau = P.get("ret_tau", {}).get(f"{cond}:{k}", tau)
                        fd = fallback_arrays(C, exs, model, cond, method, k, tau, retr=retr, dev=dev)
                        if fd is None:
                            continue
                        cpu = np.array([(C.dev_cpu if dev else C.cpu)["bm25"][e["id"]]["cpu_s"] for e in exs])
                        lat_add = EMB_Q["mean_s"] if retr == "emb" else 0.0          # request embedding (CPU)
                        cpu = cpu + (EMB_Q["mean_s"] * EMB_Q["threads"] if retr == "emb" else 0.0)
                        ev = evaluate(fd["dec"], exs)
                        rec = [ret_row(C, model, retr, cond, e, k, dev=dev).get("retrieval_recall") for e in exs]
                        rec = [x for x in rec if x is not None]
                        lat = np.array([(C.dev_cpu if dev else C.cpu)["bm25"][e["id"]]["cpu_s"] for e in exs]) + lat_add + fd["lat"]
                        ev.update({"retrieval_recall": round(float(np.mean(rec)), 4) if rec and k != "full" else 1.0,
                                   "latency_p50_ms": round(1000 * X.pct(lat, 50), 2), "latency_p95_ms": round(1000 * X.pct(lat, 95), 2),
                                   "latency_p99_ms": round(1000 * X.pct(lat, 99), 2), "mean_prompt_tokens": round(float(fd["tok"].mean()), 1),
                                   "gpu_s_per_1k": round(1000 * float(fd["gpu_s"].mean()), 3),
                                   "usd_per_1k_illustrative": round(1000 * (float(fd["gpu_s"].mean()) * GPU_USD_H + float(cpu.mean()) * CPU_USD_H) / 3600, 5),
                                   "rate_7b": 1.0 if model == "7b" else 0.0, "rate_1p5b": 1.0 if model == "1.5b" else 0.0})
                        out[f"{retr}{k}>{model}:{cond}:{method}" if k != "full" else f"full>{model}:{cond}:{method}"] = ev
    for router, key in (("bm25", "bm25"), ("embedding", "embedding")):
        rows = [(C.dev_cpu if dev else C.cpu)[router][e["id"]] for e in exs]
        preds = [X.rule_score(r["scores"], r["tool_ids"], P["cpu_tau"][router]) for r in rows]
        cpu = np.array([r["cpu_s"] for r in rows])
        lat = cpu + (EMB_Q["mean_s"] if router == "embedding" else 0.0)
        cpu = cpu + (EMB_Q["mean_s"] * EMB_Q["threads"] if router == "embedding" else 0.0)
        ev = evaluate(preds, exs)
        ev.update({"latency_p50_ms": round(1000 * X.pct(lat, 50), 3), "latency_p95_ms": round(1000 * X.pct(lat, 95), 3),
                   "latency_p99_ms": round(1000 * X.pct(lat, 99), 3), "gpu_s_per_1k": 0.0, "cpu_s_per_1k": round(1000 * float(cpu.mean()), 3),
                   "usd_per_1k_illustrative": round(1000 * float(cpu.mean()) * CPU_USD_H / 3600, 7), "rate_7b": 0.0, "rate_1p5b": 0.0,
                   "note": "embedding: includes the measured CPU request-embedding cost (mean 71 ms, 4 threads)" if router == "embedding" else ""})
        out[f"cpu:{key}:thr"] = ev
    return out


def fit_ret_tau(C, P):
    """p_call thresholds for the 1.5B on retrieval subsets (dev core + dev scale)"""
    P["ret_tau"] = {}
    exs = C.dev_core + C.dev_scale
    for cond in SEL_CONDS:
        for k in (3, 5, 10, 20):
            rows, ee = [], []
            for e in exs:
                if k >= e["k"]:
                    continue
                r = ret_row(C, "1.5b", "bm25", cond, e, k, dev=True)
                if r is not None:
                    rows.append(r)
                    ee.append(e)
            if len(rows) > 50:
                P["ret_tau"][f"{cond}:{k}"] = X.fit_threshold([r["p_call"] for r in rows], lambda v, t, i: llm_decide(rows[i], "thr", t), ee)


def select_hybrids(cfgs, ref7_dev):
    """pre-declared selection rules (D-070), on dev only"""
    sel = {}
    elig = [c for c in cfgs if c["dev_7b"] <= 0.5]
    if elig:
        sel["H_acc"] = max(elig, key=lambda c: (round(c["dev_acc"], 6), -c["dev_cost"]))
    near = [c for c in cfgs if c["dev_acc"] >= ref7_dev - 0.01]
    if near:
        sel["H_cost"] = min(near, key=lambda c: (c["dev_cost"], -c["dev_acc"]))
    no7 = [c for c in cfgs if c["fallback"][0] == "1.5b" and c["kind"] == "gate"]
    if no7:
        sel["H_no7b"] = max(no7, key=lambda c: (round(c["dev_acc"], 6), -c["dev_cost"]))
    return sel


def pareto(points, xk, yk):
    pts = sorted(points, key=lambda p: (p[xk], -p[yk]))
    out, best = [], -1
    for p in pts:
        if p[yk] > best:
            out.append(p)
            best = p[yk]
    return out


E4_CORRECT = {}


def gates(C, out, E1, E3, sel):
    """pre-registered gates (D-070). sel: frozen selections (confirm) or None -> dev preview with the same rules"""
    sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
    import p1e_freeze as FZ
    if sel is None:
        e3b, e3s = FZ.select_e3(out["E3"]) if out["E3"] else (None, None)
        sel = {"E1": FZ.select_e1(out["E1"]["methods"]), "E1_baseline": FZ.BASE_E1, "E1_secondary_baseline": FZ.BASE_E1_SECONDARY,
               "E3": e3b, "E3_single_prompt": e3s, "E3_baseline": FZ.BASE_E3, "E4": "H_acc"}
    G = {"selected": sel}
    core = C.sets["core"]
    cl = [e["provenance"]["pid"] for e in core]
    nc_idx = [i for i, e in enumerate(core) if e["label"] == "no_call"]
    M = out["E1"]["methods"]
    for base_key in ("E1_baseline", "E1_secondary_baseline"):
        m, b = sel["E1"], sel[base_key]
        if not m or m not in E1["methods"]:
            continue
        cm, cb = E1["methods"][m]["_correct"], E1["methods"][b]["_correct"]
        mm, bb = M[m]["core"], M[b]["core"]
        nc_d = X.paired_bootstrap([cm[i] for i in nc_idx], [cb[i] for i in nc_idx], [cl[i] for i in nc_idx])
        jd = X.paired_bootstrap(cm, cb, cl)
        r = {"method": m, "baseline": b, "joint": {"method": mm["joint_accuracy"], "baseline": bb["joint_accuracy"], **jd, "mcnemar": X.mcnemar(cm, cb)},
             "no_call_accuracy": {"method": mm["no_call_accuracy"], "baseline": bb["no_call_accuracy"], **nc_d},
             "call_on_nocall_rate_reduction_pp": round(100 * (mm["no_call_accuracy"] - bb["no_call_accuracy"]), 2),
             "tool_call_recall_drop_pp": round(100 * (bb["tool_call_recall"] - mm["tool_call_recall"]), 2),
             "correct_tool_accuracy_drop_pp": round(100 * (bb["correct_tool_accuracy"] - mm["correct_tool_accuracy"]), 2),
             "false_positive_call_rate": {"method": mm["false_positive_call_rate"], "baseline": bb["false_positive_call_rate"]},
             "wrong_tool_rate": {"method": mm["wrong_tool_rate"], "baseline": bb["wrong_tool_rate"]}}
        r["pass"] = {"a": r["call_on_nocall_rate_reduction_pp"] >= 15 and nc_d["ci95"][0] > 0,
                     "b": jd["delta"] >= 0.03 and jd["ci95"][0] > 0,
                     "c": r["tool_call_recall_drop_pp"] <= 3, "d": r["correct_tool_accuracy_drop_pp"] <= 3}
        r["pass"]["all"] = all(r["pass"].values())
        G["G1" if base_key == "E1_baseline" else "G1_vs_secondary_baseline"] = r
    # G2 position
    def per_base(name):
        parts = name.split(":")
        k = ":".join(parts[:2])
        if k not in E3:
            return None
        v = E3[k]
        if len(parts) == 3:
            byp = v[f"_{parts[2]}_tool"]
        else:
            byp = v["_tool_correct_by_pos"]
        n = len(v["_tool_bases"])
        avg = [float(np.mean([byp[r_][i] for r_ in range(10)])) for i in range(n)]
        gap = [byp[0][i] - byp[9][i] for i in range(n)]
        return avg, gap
    for key in ("E3", "E3_single_prompt"):
        if sel.get(key) and per_base(sel[key]) and per_base(sel["E3_baseline"]):
            (am, gm), (ab, gb) = per_base(sel[key]), per_base(sel["E3_baseline"])
            gd = X.paired_bootstrap(gm, gb)
            ad = X.paired_bootstrap(am, ab)
            red = 1 - (np.mean(gm) / np.mean(gb)) if np.mean(gb) else None
            prompts = int(sel[key].split("vote")[1]) if "vote" in sel[key] else 1
            r = {"method": sel[key], "baseline": sel["E3_baseline"], "gap_method": round(float(np.mean(gm)), 4), "gap_baseline": round(float(np.mean(gb)), 4),
                 "gap_reduction": round(float(red), 4) if red is not None else None, "gap_difference": gd, "avg_tool_accuracy_difference": ad,
                 "avg_tool_accuracy": {"method": round(float(np.mean(am)), 4), "baseline": round(float(np.mean(ab)), 4)},
                 "prompts_per_request": prompts, "llm_requests_per_request": prompts * (1 if sel[key].split(":")[1] == "greedy" else 2)}
            r["pass"] = {"a": red is not None and red >= 0.5 and (gd["ci95"][1] < 0 or gd["ci95"][0] > 0), "b": ad["ci95"][0] > -0.02}
            r["pass"]["all"] = all(r["pass"].values())
            G["G2" if key == "E3" else "G2_single_prompt"] = r
    # G3 hybrid
    E4c = out["E4"].get("core", {})
    if "H_acc" in E4c.get("selected_eval", {}) and "7b:R_id:greedy" in M:
        h = E4c["selected_eval"]["H_acc"]
        s7 = M["7b:R_id:greedy"]
        f7 = E4c["fixed"].get("full>7b:R_id:greedy", {})
        vs = E4c["vs_7b"]["H_acc"]
        r = {"hybrid": {k: h[k] for k in ("joint_accuracy", "no_call_accuracy", "correct_tool_accuracy", "wrong_tool_rate", "rate_7b", "rate_1p5b",
                                          "direct_coverage", "llm_fallback_rate", "usd_per_1k_illustrative", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms")},
             "seven_b": {"joint_accuracy": s7["core"]["joint_accuracy"], "no_call_accuracy": s7["core"]["no_call_accuracy"],
                         "usd_per_1k_illustrative": f7.get("usd_per_1k_illustrative"), "latency_p50_ms": f7.get("latency_p50_ms"),
                         "latency_p95_ms": f7.get("latency_p95_ms"), "xdomain_joint": (s7.get("xdomain") or {}).get("joint_accuracy")},
             "difference_vs_7b": vs, "hybrid_xdomain_joint": (h.get("xdomain") or {}).get("joint_accuracy")}
        r["pass"] = {"a": vs["ci95"][0] > -0.02, "b": h["rate_7b"] <= 0.5,
                     "c": f7.get("usd_per_1k_illustrative") is not None and h["usd_per_1k_illustrative"] < f7["usd_per_1k_illustrative"],
                     "d": h["no_call_accuracy"] >= s7["core"]["no_call_accuracy"] - 0.05,
                     "e": r["hybrid_xdomain_joint"] is not None and r["seven_b"]["xdomain_joint"] is not None and r["hybrid_xdomain_joint"] >= r["seven_b"]["xdomain_joint"] - 0.05}
        r["pass"]["all"] = all(r["pass"].values())
        G["G3"] = r
    return G


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm"], required=True)
    a = ap.parse_args()
    if a.split == "confirm":
        if not FREEZE.exists():
            raise SystemExit("protocol freeze missing: confirm outputs stay sealed")
        frozen = json.loads(FREEZE.read_text())
    C = Ctx(a.split)
    LAT.update(lat_table(C))
    cost_model(C)
    P = fit_e1(C)
    fit_ret_tau(C, P)
    out = {"split": a.split, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "set_sizes": {k: len(v) for k, v in C.sets.items()} | {"scale": len(C.scale)},
           "params_dev_fit": public(P), "cost_model": COST,
           "prices_illustrative": {"gpu_usd_per_h": GPU_USD_H, "cpu_usd_per_vcpu_h": CPU_USD_H}, "embedding_query_cpu": EMB_Q}
    # lexically-hard stratum (pre-registered in D-070): defined by BM25's own errors -> compares LLM methods only
    tb = P["cpu_tau"]["bm25"]
    C.sets["lexhard"] = [e for e in C.sets["core"] if (e["label"] == "tool" and top_stats(C.cpu["bm25"][e["id"]])[2] not in e["gold"])
                         or (e["label"] == "no_call" and max(C.cpu["bm25"][e["id"]]["scores"]) >= tb)]
    out["set_sizes"]["lexhard"] = len(C.sets["lexhard"])
    E1 = e1(C, P)
    out["E2"] = e2(C, E1)
    out["E1"] = {"methods": {m: {k: v for k, v in d.items() if not k.startswith("_")} for m, d in E1["methods"].items()},
                 "calibration": E1["calibration"], "pr_curves": E1["pr_curves"]}
    E3 = e3(C, P)
    out["E3"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in E3.items()}
    E1_full, E3_full = E1, E3
    # paired position comparisons (clustered by base request): avg tool accuracy over rotations, mitigation vs R_id greedy
    pc = []
    for k, v in E3.items():
        if k == "R_id:greedy" or "R_id:greedy" not in E3:
            continue
        ref = E3["R_id:greedy"]
        if v.get("_tool_bases") != ref.get("_tool_bases"):
            continue
        a_ = [np.mean([v["_tool_correct_by_pos"][r][i] for r in range(10)]) for i in range(len(v["_tool_bases"]))]
        b_ = [np.mean([ref["_tool_correct_by_pos"][r][i] for r in range(10)]) for i in range(len(ref["_tool_bases"]))]
        ga = [v["_tool_correct_by_pos"][0][i] - v["_tool_correct_by_pos"][9][i] for i in range(len(v["_tool_bases"]))]
        gb = [ref["_tool_correct_by_pos"][0][i] - ref["_tool_correct_by_pos"][9][i] for i in range(len(ref["_tool_bases"]))]
        pc.append({"method": k, "vs": "R_id:greedy", "avg_tool_acc": X.paired_bootstrap(a_, b_),
                   "first_last_gap": X.paired_bootstrap(ga, gb)})
    out["E3_paired"] = pc
    # E4 hybrid: core composite (K = 10) and registry sizes (scale)
    ref7_dev = None
    devM = E1["methods"].get("7b:R_id:greedy")
    E4 = {"core": {}, "scale": {}}
    global E4_CORRECT
    E4_CORRECT = {}
    if ("7b", "main", "R_id") in C.dev_llm:
        d7 = [X.correct(X.outcome_x(llm_decide(C.row("7b", "main", "R_id", e["id"], dev=True), "greedy"), e)) for e in C.dev_core]
        ref7_dev = float(np.mean(d7))
        cfgs = hybrid_search(C, C.sets["core"], C.dev_core, P, "core")
        sel = select_hybrids(cfgs, ref7_dev)
        E4["core"]["dev_7b_reference"] = ref7_dev
        E4["core"]["n_configs"] = len(cfgs)
        E4["core"]["selected"] = {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in sel.items()}
        E4["core"]["selected_eval"] = {}
        for k, cfg in sel.items():
            ev = apply_cfg(C, cfg, C.sets["core"])
            E4["core"]["selected_eval"][k] = strip(ev)
            E4["core"]["selected_eval"][k]["_correct"] = ev["_correct"]
            xd = apply_cfg(C, cfg, C.sets["xdomain"]) if C.sets["xdomain"] else None
            E4["core"]["selected_eval"][k]["xdomain"] = strip(xd) if xd else None
            pv = apply_cfg(C, cfg, C.sets["provisional"]) if C.sets["provisional"] else None
            E4["core"]["selected_eval"][k]["provisional"] = strip(pv) if pv else None
        fx = fixed_pipelines(C, C.sets["core"], P, ["full", 3, 5])
        E4["core"]["fixed"] = {k: strip(v) for k, v in fx.items()}
        # dev Pareto frontier (configs) for figures
        E4["core"]["dev_pareto_cost"] = pareto([{"acc": c["dev_acc"], "cost": c["dev_cost"], "rate7": c["dev_7b"], "kind": c["kind"],
                                                 "fb": "/".join(map(str, c["fallback"][:4]))} for c in cfgs], "cost", "acc")
        curve = collections.defaultdict(dict)
        for c in cfgs:
            key = f"{c['kind']}:{c['fallback'][0]}"
            b = round(min(c["dev_esc"], 0.999) // 0.05 * 0.05, 2)
            curve[key][b] = max(curve[key].get(b, 0.0), c["dev_acc"])
        E4["core"]["dev_fallback_curve"] = {k: dict(sorted(v.items())) for k, v in curve.items()}
        # paired comparisons vs the matched 7B on the evaluated split
        if "7b:R_id:greedy" in E1["methods"]:
            ref = E1["methods"]["7b:R_id:greedy"]["_correct"]
            cl = [e["provenance"]["pid"] for e in C.sets["core"]]
            E4["core"]["vs_7b"] = {k: X.paired_bootstrap(v["_correct"], ref, cl) for k, v in E4["core"]["selected_eval"].items()}
            E4_CORRECT.update({k: v["_correct"] for k, v in E4["core"]["selected_eval"].items()})
            for k in E4["core"]["selected_eval"]:
                E4["core"]["selected_eval"][k].pop("_correct", None)
        # registry sizes
        for R in (5, 10, 20, 50, 100):
            exs = [e for e in C.scale if e["k"] == R]
            dexs = [e for e in C.dev_scale if e["k"] == R]
            if not exs:
                continue
            fxs = fixed_pipelines(C, exs, P, ["full", 3, 5, 10, 20])
            cf = hybrid_search(C, exs, dexs, P, "scale")
            r7 = [X.correct(X.outcome_x(llm_decide(C.row("7b", "scale", "R_id", e["id"], dev=True), "greedy") or "INVALID", e)) for e in dexs
                  if C.row("7b", "scale", "R_id", e["id"], dev=True) is not None]
            sl = select_hybrids(cf, float(np.mean(r7)) if r7 else 1.0)
            E4["scale"][R] = {"fixed": {k: strip(v) for k, v in fxs.items()},
                              "selected": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in sl.items()},
                              "selected_eval": {k: strip(apply_cfg(C, v, exs)) for k, v in sl.items()}}
    out["E4"] = E4
    # E5: cross-domain vs core, per domain / phrasing / novelty, per unseen dimension
    E5 = {}
    xd = C.sets["xdomain"]
    if xd:
        M = e1_methods(C, P, xd)
        Mc = e1_methods(C, P, C.sets["core"])
        for m, preds in M.items():
            d = {"xdomain": strip(evaluate(preds, xd)), "core": strip(evaluate(Mc[m], C.sets["core"]))}
            for dom in sorted({e["domain"] for e in xd}):
                idx = [i for i, e in enumerate(xd) if e["domain"] == dom]
                d[f"domain:{dom}"] = evaluate([preds[i] for i in idx], [xd[i] for i in idx])["joint_accuracy"]
            for ph in ("lexical", "paraphrase"):
                idx = [i for i, e in enumerate(xd) if e["provenance"].get("phrasing") == ph]
                d[f"phrasing:{ph}"] = evaluate([preds[i] for i in idx], [xd[i] for i in idx])["joint_accuracy"]
            for nv in (True, False):
                idx = [i for i, e in enumerate(xd) if e["provenance"].get("gold_novel_function") is nv]
                if idx:
                    d[f"novel_function:{nv}"] = evaluate([preds[i] for i in idx], [xd[i] for i in idx])["joint_accuracy"]
            core = C.sets["core"]
            for name, f in (("std_seen_group", lambda e: e["track"] == "std" and e["provenance"].get("gold_group") == "seen"),
                            ("std_unseen_group", lambda e: e["track"] == "std" and e["provenance"].get("gold_group") == "unseen"),
                            ("family", lambda e: e["track"] == "family")):
                idx = [i for i, e in enumerate(core) if f(e)]
                d[f"dimension:{name}"] = evaluate([Mc[m][i] for i in idx], [core[i] for i in idx])["joint_accuracy"]
            E5[m] = d
    out["E5"] = E5
    est = {}
    lat_rows = C.dev_llm.get(("1.5b", "latency", "N_name"), {})
    for K in sorted({r["k"] for r in lat_rows.values()}):
        rr = [r for r in lat_rows.values() if r["k"] == K and r.get("latency_a")]
        if len(rr) > 5:
            b_, a_ = np.polyfit([r["n_out"] for r in rr], [r["latency_a"] for r in rr], 1)
            est[f"k{K}"] = {"intercept_ms": round(1000 * a_, 1), "ms_per_output_token": round(1000 * b_, 2),
                            "mean_output_tokens_full": round(float(np.mean([r["n_out"] for r in rr])), 1),
                            "early_stop_estimate_ms_at_16_tokens": round(1000 * (a_ + 16 * b_), 1)}
    out["native_early_stop_estimate"] = est
    out["latency_single_stream"] = {f"{m}:{c}:k{k}": {"n": len(v), "p50_ms": round(1000 * X.pct(v, 50), 1), "p95_ms": round(1000 * X.pct(v, 95), 1),
                                                      "p99_ms": round(1000 * X.pct(v, 99), 1)} for (m, c, k), v in sorted(LAT.items())}
    # regression vs P1-C (historical confirm, same engine and prompts)
    reg = {}
    for cond in ("R_id", "N_name"):
        rp = DIRS["1.5b"] / f"regress.{cond}.regress.jsonl"
        rows = {r["id"]: r for r in map(json.loads, open(rp))} if rp.exists() else {}
        old = {}
        src = {"R_id": "base_zero_main.jsonl", "N_name": "base_native_main.jsonl"}[cond]
        p = ROOT / "results/paper1_runs/w1b" / src
        if p.exists() and rows:
            for l in open(p):
                r = json.loads(l)
                old[r["id"]] = r
            same = [rows[i]["pred"] == old[i]["pred"] for i in rows if i in old]
            reg[cond] = {"n": len(same), "identical_decisions": round(float(np.mean(same)), 4),
                         "acc_now": round(float(np.mean([X.correct(rows[i]["outcome"]) for i in rows])), 4),
                         "acc_p1c": round(float(np.mean([X.correct(old[i]["outcome"]) for i in rows if i in old])), 4)}
    out["regression_p1c"] = reg
    # model-agreement label screen (not ground truth): BM25 (dev threshold), 7B greedy and 1.5B native greedy agree
    # with each other and disagree with the label
    scr = collections.Counter()
    for e in C.sets["core"] + C.sets["provisional"] + C.sets["xdomain"]:
        r7 = C.row("7b", "main", "R_id", e["id"])
        r15 = C.row("1.5b", "main", "N_name", e["id"])
        if r7 is None or r15 is None:
            continue
        b = X.rule_score(C.cpu["bm25"][e["id"]]["scores"], C.cpu["bm25"][e["id"]]["tool_ids"], P["cpu_tau"]["bm25"])
        ds = {b, r7["pred"], r15["pred"]}
        scr[f"{e['track']}:n"] += 1
        if len(ds) == 1 and not X.correct(X.outcome_x(b, e)):
            scr[f"{e['track']}:agree_against_label"] += 1
    out["label_screen"] = dict(sorted(scr.items()))
    out["gates"] = gates(C, out, E1_full, E3_full, frozen["selected"] if a.split == "confirm" else None)
    if a.split == "confirm":
        out["frozen_selection_check"] = {"hybrid": {k: v for k, v in E4["core"].get("selected", {}).items()} == frozen.get("hybrid_selected"),
                                         "params": public(P) == frozen.get("params_dev_fit")}
        if not all(out["frozen_selection_check"].values()):
            raise SystemExit(f"dev-fitted selections differ from the freeze: {out['frozen_selection_check']}")
    p = RUNS / f"analysis_{a.split}.json"
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
