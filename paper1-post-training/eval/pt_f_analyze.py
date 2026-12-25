"""Paper 1 / PT-F1 to PT-F4 (D-081): paired frontier comparison, candidate scalability, automated failure analysis and
accuracy-latency-cost (CPU). Descriptive / retrospective: every split used here was analysed before.

  python paper1-post-training/eval/pt_f_analyze.py [--kimi-confirm RUN_DIR] [--kimi-scale RUN_DIR] [--kimi-p1b RUN_DIR]
Inputs (per-item files stay local / gitignored; sha256 of every frozen-arm file is checked against its freeze):
  Paper 1 confirm   results/pt_runs/r1/sealed/conf.*  (+ shared7b conf7b)            -> F1, F3
  scale (R_name)    results/pt_runs/f1/sealed/fscale.* (+ shared7b fscale7b)          -> F2
  scale position    results/pt_runs/f1/sealed/fpos.*                                   -> F2
  perturbations     results/pt_runs/f1/sealed/fpert.* (+ shared7b fpert7b)             -> F3
  latency           results/pt_runs/f1/sealed/flat.* (+ shared7b flat7b); window log   -> F4
  Kimi              bedrock-runtime results/tool_routing/<run>/results.jsonl (optional; P1-B run uses the Tool-ID prompt)
Statistics: paired item bootstrap (4,000, seed 0); scale comparisons cluster by request (the same 300 requests at every
K); multi-seed methods use per-item seed-averaged correctness; per-seed values reported separately.
Writes results/PT_F_comparison.json (aggregates only) and reports/figures/pt_f_*.svg.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from routing.core import norm_name, tokens  # noqa: E402
from routing.svgplot import plot  # noqa: E402
import pt_r_subsets as SUB  # noqa: E402

R = ROOT / "results/pt_runs"
PT = ROOT / "data/processed/pt"
PRIMARY = ("seen_tool", "unseen_tool", "nocall", "family")
SEEDED = {"SFT": ["sft42", "sft43", "sft44"], "GRPO": ["g42", "g43", "g44"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


def kimi_rows(run_dir):
    """bedrock-runtime results.jsonl -> {id: {pred}}; latest successful record wins; failures -> INVALID."""
    if not run_dir:
        return None, None
    out = {}
    for r in map(json.loads, open(Path(run_dir) / "results.jsonl")):
        if r["ok"] or not out.get(r["id"], {}).get("ok"):
            out[r["id"]] = r
    man = json.loads((Path(run_dir) / "manifest.json").read_text())
    return {i: {"pred": (r["pred"] if r["ok"] else "INVALID"), "api_failure": not r["ok"], "latency_ms": r.get("latency_ms"),
                "total_ms": r.get("total_ms"), "cost_usd": r.get("cost_usd"), "output_tokens": r.get("output_tokens"),
                "n_prompt": (r.get("input_tokens") or 0) + (r.get("cache_read_input_tokens") or 0) + (r.get("cache_write_input_tokens") or 0)}
            for i, r in out.items()}, man


def boot(d, clusters=None, B=4000, seed=0):
    d = np.asarray(d, float)
    if clusters is None:
        idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
        m = d[idx].mean(1)
    else:
        keys = {}
        cid = np.array([keys.setdefault(c, len(keys)) for c in clusters])
        G = len(keys)
        sums = np.bincount(cid, weights=d, minlength=G)
        cnts = np.bincount(cid, minlength=G).astype(float)
        dr = np.random.default_rng(seed).integers(0, G, size=(B, G))
        m = sums[dr].sum(1) / cnts[dr].sum(1)
    return round(float(d.mean()), 4), [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def signflip(d, N=20000, seed=0):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    nz = d[d != 0]
    if not len(nz):
        return 1.0
    rng = np.random.default_rng(seed)
    cnt = sum(int((np.abs((rng.choice([-1.0, 1.0], size=(2000, len(nz))) * nz).sum(1) / len(d)) >= obs - 1e-12).sum()) for _ in range(N // 2000))
    return (cnt + 1) / (N + 1)


def verdict(ci):
    return "outperforms" if ci[0] > 0 else ("reference better" if ci[1] < 0 else ("non-inferior within 1 pp" if ci[0] > -0.01 else "inconclusive"))


def summarize(rows, items, ids):
    outs = [X.outcome_x(rows[i]["pred"], items[i]) for i in ids]
    s = X.summarize(outs, [items[i]["label"] for i in ids])
    s["api_failure_rate"] = round(sum(bool(rows[i].get("api_failure")) for i in ids) / len(ids), 4) if ids else None
    return s


def correct_vec(rows, items, ids):
    return np.array([int(X.correct(X.outcome_x(rows[i]["pred"], items[i]))) for i in ids])


def window_throughput(log):
    """(tag, model) -> rows_per_s, from the window driver log (pt_eval prints one JSON line per model)."""
    out, tag = {}, None
    if not Path(log).exists():
        return out
    for line in open(log):
        m = re.search(r"--tag (\S+)", line)
        if "job[" in line and m:
            tag = m.group(1)
            wk = re.search(r"--workers (\d+)", line)
            tag = tag + ("@1" if wk and wk.group(1) == "1" else "")
        elif line.startswith("{") and '"rows_per_s"' in line and tag:
            d = json.loads(line)
            out[f"{tag}:{d['model']}"] = {"rows_per_s": d["rows_per_s"], "n": d["n"], "wall_s": d["wall_s"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimi-confirm")
    ap.add_argument("--kimi-scale")
    ap.add_argument("--kimi-p1b", default=None, help="the D-080 P1-B run (Tool-ID prompt); scale items reused descriptively")
    ap.add_argument("--kimi-position", default=None, help="matched-interface Kimi run on f_scale_position (optional, partial)")
    a = ap.parse_args()
    OUT = {"decision": "D-081", "classification": "retrospective / descriptive (all splits analysed before)"}
    FR = json.loads((ROOT / "results/PT_R_freeze_r1.json").read_text())
    # ------------------------------------------------------------------ F1 paired comparison on the Paper 1 confirm split
    items = {e["id"]: e for e in map(json.loads, open(PT / "confirm.jsonl"))}
    assert sha(PT / "confirm.jsonl") == FR["confirm_sha256"]
    T = SUB.tags_for("confirm")
    ids = sorted(items)
    prim = [i for i in ids if items[i]["track"] in PRIMARY]
    c = lambda m: R / "r1/sealed" / f"conf.{m}.R_name.confirm.jsonl"  # noqa: E731
    files = {"Base": [c("base")], "SFT": [c("sftsel"), c("s43_500"), c("s44_500")], "GRPO": [c("gC150"), c("g43_150"), c("g44_150")],
             "SFT+GRPO": [c("gD050")], "Qwen2.5-7B": [R / "shared7b/sealed/conf7b.Qwen2.5-7B-Instruct.R_name.confirm.jsonl"]}
    for lst in files.values():
        for p in lst:
            reg = FR["sealed"] if "r1" in str(p) else FR["sealed_7b"]
            assert sha(p) == reg[p.name]["sha256"], f"{p.name} differs from its freeze"
    runs = {k: [load(p) for p in v] for k, v in files.items()}
    kc, kman = kimi_rows(a.kimi_confirm)
    if kc:
        assert kman["dataset"]["sha256"] == FR["confirm_sha256"] and kman["config"]["prompt_mode"] == "R_name"
        runs["Kimi K3.1"] = [kc]
    F1 = {"n_items": len(ids), "n_primary": len(prim), "kimi_available": bool(kc), "methods": {}}
    for name, rl in runs.items():
        per = []
        for rr in rl:
            d = {"primary": summarize(rr, items, prim)}
            for tr in ("seen_tool", "unseen_tool", "nocall", "family", "hard"):
                d[tr] = summarize(rr, items, [i for i in ids if items[i]["track"] == tr])
            per.append(d)
        v = [d["primary"]["joint_accuracy"] for d in per]
        F1["methods"][name] = {"per_seed": per, "joint_per_seed": v, "mean": round(statistics.mean(v), 4),
                               "sd": round(statistics.stdev(v), 4) if len(v) > 1 else None, "min": min(v), "max": max(v)}

    def avgvec(name, sub):
        return np.mean([correct_vec(rr, items, sub) for rr in runs[name]], axis=0)
    ref = "Kimi K3.1" if kc else "Qwen2.5-7B"
    P = {}
    for name in runs:
        if name == ref:
            continue
        for sub_name, sub in (("primary", prim), ("all_1688", ids), ("hard", [i for i in ids if items[i]["track"] == "hard"]),
                              ("nocall", [i for i in ids if items[i]["track"] == "nocall"])):
            d = avgvec(name, sub) - avgvec(ref, sub)
            dm, ci = boot(d)
            P[f"{name} - {ref} | {sub_name}"] = {"delta": dm, "ci95": ci, "p_signflip": signflip(d), "verdict_vs_ref": verdict(ci), "n": len(sub)}
        if len(runs[name]) > 1:
            P[f"{name} - {ref} | primary | per seed"] = [dict(zip(("delta", "ci95"), boot(correct_vec(rr, items, prim) - avgvec(ref, prim)))) for rr in runs[name]]
    F1["reference"] = ref
    F1["paired"] = P
    OUT["F1"] = F1
    # ------------------------------------------------------------------ F2 candidate scalability (Baseline scale items, R_name)
    sc = {e["id"]: e for e in map(json.loads, open(PT / "f_scale.jsonl"))}
    sids = sorted(sc)
    train_tools = {norm_name(c_["name"]) for s in ("train_sft", "train_grpo") for e in map(json.loads, open(PT / f"{s}.jsonl")) for c_ in e["candidates"]}
    f = lambda m, tag="fscale", d="f1": R / d / "sealed" / f"{tag}.{m}.R_name.confirm.jsonl"  # noqa: E731
    srun = {"Base": [load(f("fbase"))], "SFT": [load(f(m)) for m in SEEDED["SFT"]], "GRPO": [load(f(m)) for m in SEEDED["GRPO"]],
            "SFT+GRPO": [load(f("gD050"))], "Qwen2.5-7B": [load(f("Qwen2.5-7B-Instruct", "fscale7b", "shared7b"))]}
    ks, ksman = kimi_rows(a.kimi_scale)
    if ks:
        assert ksman["config"]["prompt_mode"] == "R_name" and ksman["dataset"]["sha256"].startswith("46803f49")
        srun["Kimi K3.1"] = [ks]
    # descriptive extra rows with the Baseline Tool-ID prompt (not the trained interface)
    desc = {}
    q7 = {r["id"]: r for r in map(json.loads, open(R.parent / "paper1_runs/shared7b/q7b_zero_main.jsonl")) if r["id"] in sc}
    desc["Qwen2.5-7B (Tool-ID prompt, D-080 table)"] = [q7]
    kp, _ = kimi_rows(a.kimi_p1b)
    if kp:
        desc["Kimi K3.1 (Tool-ID prompt, D-080 run)"] = [{i: kp[i] for i in sc}]
    srun = {k: [x for x in v if x] for k, v in srun.items()}
    srun = {k: v for k, v in srun.items() if v and all(set(sc) <= set(x) for x in v)}
    pid = lambda i: i.split(".")[2]  # noqa: E731
    gold_trained = {i: (norm_name(next(c_["name"] for c_ in sc[i]["candidates"] if c_["tool_id"] in sc[i]["gold"])) in train_tools)
                    if sc[i]["label"] == "tool" else None for i in sids}
    F2 = {"items": len(sids), "requests": len({pid(i) for i in sids}), "audit": json.loads((ROOT / "results/PT_F2_scale_audit.json").read_text())["verdict"],
          "methods": {}, "descriptive_tool_id_prompt": {}}
    for group, dct in (("methods", srun), ("descriptive_tool_id_prompt", desc)):
        for name, rl in dct.items():
            res = {}
            for K in (5, 10, 20, 50, 100):
                kid = [i for i in sids if sc[i]["k"] == K]
                per = [summarize(rr, sc, kid) for rr in rl]
                res[str(K)] = {"joint": round(statistics.mean(p["joint_accuracy"] for p in per), 4),
                               "joint_per_seed": [p["joint_accuracy"] for p in per],
                               "no_call": round(statistics.mean(p["no_call_accuracy"] for p in per), 4),
                               "wrong_tool_rate": round(statistics.mean(p["wrong_tool_rate"] for p in per), 4),
                               "unnecessary_call_rate": round(statistics.mean(p["false_positive_call_rate"] for p in per), 4),
                               "ci95_items": per[0]["joint_accuracy_ci95"] if len(per) == 1 else None}
                for gt in (True, False):
                    tid = [i for i in kid if gold_trained[i] is gt]
                    res[str(K)][f"tool_items_gold_{'trained' if gt else 'untrained'}"] = round(float(np.mean([correct_vec(rr, sc, tid).mean() for rr in rl])), 4)
            k5 = sorted(i for i in sids if sc[i]["k"] == 5)
            k100 = {pid(i): i for i in sids if sc[i]["k"] == 100}
            d = np.mean([correct_vec(rr, sc, k5) - correct_vec(rr, sc, [k100[pid(i)] for i in k5]) for rr in rl], axis=0)
            dm, ci = boot(d)
            res["degradation_k5_minus_k100"] = {"delta": dm, "ci95": ci}
            toks = [rr[i].get("n_prompt") for rr in rl[:1] for i in sids if rr[i].get("n_prompt")]
            if toks:
                res["mean_prompt_tokens_by_k"] = {str(K): round(statistics.mean(rl[0][i]["n_prompt"] for i in sids if sc[i]["k"] == K), 1) for K in (5, 10, 20, 50, 100)}
            F2[group][name] = res
    sref = "Kimi K3.1" if "Kimi K3.1" in srun else "Qwen2.5-7B"
    SP = {}
    for name in srun:
        if name == sref:
            continue
        for K in (5, 20, 100):
            kid = [i for i in sids if sc[i]["k"] == K]
            d = np.mean([correct_vec(rr, sc, kid) for rr in srun[name]], axis=0) - np.mean([correct_vec(rr, sc, kid) for rr in srun[sref]], axis=0)
            dm, ci = boot(d)
            SP[f"{name} - {sref} | K={K}"] = {"delta": dm, "ci95": ci}
        d = np.mean([correct_vec(rr, sc, sids) for rr in srun[name]], axis=0) - np.mean([correct_vec(rr, sc, sids) for rr in srun[sref]], axis=0)
        dm, ci = boot(d, clusters=[pid(i) for i in sids])
        SP[f"{name} - {sref} | all K (clustered by request)"] = {"delta": dm, "ci95": ci}
        # pre-registered equivalence (D-083): 90% clustered CI of the pooled difference within +-2 pp
        if sref == "Kimi K3.1":
            ds = np.mean([correct_vec(rr, sc, sids) for rr in srun[name]], axis=0) - correct_vec(srun[sref][0], sc, sids)
            keys = {}
            cid = np.array([keys.setdefault(pid(i), len(keys)) for i in sids])
            G = len(keys)
            sums, cnts = np.bincount(cid, weights=ds, minlength=G), np.bincount(cid, minlength=G).astype(float)
            dr = np.random.default_rng(0).integers(0, G, size=(4000, G))
            m = sums[dr].sum(1) / cnts[dr].sum(1)
            ci90 = [round(float(np.quantile(m, 0.05)), 4), round(float(np.quantile(m, 0.95)), 4)]
            SP[f"{name} - {sref} | all K (clustered by request)"].update(ci90=ci90, equivalent_within_2pp=bool(ci90[0] > -0.02 and ci90[1] < 0.02))
    F2["paired"] = SP
    if ks:   # Kimi efficiency per K (measured tokens, latency, estimated cost)
        F2["kimi_per_k"] = {str(K): {"latency_ms_p50": float(np.percentile([ks[i]["latency_ms"] for i in sids if sc[i]["k"] == K], 50)),
                                     "latency_ms_p95": float(np.percentile([ks[i]["latency_ms"] for i in sids if sc[i]["k"] == K], 95)),
                                     "total_ms_p95": float(np.percentile([ks[i]["total_ms"] for i in sids if sc[i]["k"] == K], 95)),
                                     "mean_prompt_tokens": round(statistics.mean(ks[i]["n_prompt"] for i in sids if sc[i]["k"] == K), 1),
                                     "mean_output_tokens": round(statistics.mean(ks[i]["output_tokens"] or 0 for i in sids if sc[i]["k"] == K), 1),
                                     "usd_per_1000": round(1000 * statistics.mean(ks[i]["cost_usd"] or 0 for i in sids if sc[i]["k"] == K), 3)}
                            for K in (5, 10, 20, 50, 100)}
        F2["kimi_scale_cost_usd"] = round(sum(ks[i]["cost_usd"] or 0 for i in sids), 4)
    pos = {e["id"]: e for e in map(json.loads, open(PT / "f_scale_position.jsonl"))}
    PS = {}
    for m, name in (("fbase", "Base"), ("sft42", "SFT s42"), ("g42", "GRPO s42"), ("gD050", "SFT+GRPO")):
        rr = load(R / "f1/sealed" / f"fpos.{m}.R_name.confirm.jsonl")
        if not rr:
            continue
        for K in (20, 100):
            fi = sorted(i for i in pos if pos[i]["k"] == K and pos[i]["variant"] == "gold_first")
            la = [i.replace("::gold_first", "::gold_last") for i in fi]
            d = correct_vec(rr, pos, fi) - correct_vec(rr, pos, la)
            dm, ci = boot(d)
            PS[f"{name} | K={K}"] = {"first": round(float(correct_vec(rr, pos, fi).mean()), 4), "last": round(float(correct_vec(rr, pos, la).mean()), 4),
                                     "gap": dm, "ci95": ci, "n": len(fi)}
    kpos, _ = kimi_rows(a.kimi_position)
    if kpos:
        for K in (20, 100):
            fi = sorted(i for i in pos if pos[i]["k"] == K and pos[i]["variant"] == "gold_first" and i in kpos and i.replace("::gold_first", "::gold_last") in kpos)
            if not fi:
                PS[f"Kimi K3.1 | K={K}"] = "not run (budget)"
                continue
            la = [i.replace("::gold_first", "::gold_last") for i in fi]
            d = correct_vec(kpos, pos, fi) - correct_vec(kpos, pos, la)
            dm, ci = boot(d)
            PS[f"Kimi K3.1 | K={K}"] = {"first": round(float(correct_vec(kpos, pos, fi).mean()), 4), "last": round(float(correct_vec(kpos, pos, la).mean()), 4),
                                         "gap": dm, "ci95": ci, "n": len(fi)}
    F2["position_gold_first_minus_last"] = PS
    OUT["F2"] = F2
    # ------------------------------------------------------------------ F3 automated failure analysis (Paper 1 confirm)
    sft = runs["SFT"]
    sft_maj = {i: sum(int(X.correct(X.outcome_x(rr[i]["pred"], items[i]))) for rr in sft) >= 2 for i in ids}
    refrow = runs[ref][0]
    ref_ok = {i: X.correct(X.outcome_x(refrow[i]["pred"], items[i])) for i in ids}
    cats = collections.Counter()
    for i in ids:
        cats[("SFT ok" if sft_maj[i] else "SFT wrong") + " / " + (f"{ref} ok" if ref_ok[i] else f"{ref} wrong")] += 1
    by_track = collections.defaultdict(collections.Counter)
    for i in ids:
        by_track[items[i]["track"]][("S" if sft_maj[i] else "s") + ("R" if ref_ok[i] else "r")] += 1
    descs = {c_["tool_id"]: set(tokens(c_["description"])) for e in items.values() for c_ in e["candidates"]}
    tax = collections.Counter()
    for name in ("SFT", "Qwen2.5-7B") + (("Kimi K3.1",) if kc else ()):
        rr = runs[name][0]
        for i in ids:
            o = X.outcome_x(rr[i]["pred"], items[i])
            if X.correct(o):
                continue
            e = items[i]
            if o == "wrong_tool":
                g = next(c_ for c_ in e["candidates"] if c_["tool_id"] in e["gold"])
                ch = next((c_ for c_ in e["candidates"] if c_["tool_id"] == rr[i]["pred"]), None)
                j = len(descs[g["tool_id"]] & descs[ch["tool_id"]]) / max(1, len(descs[g["tool_id"]] | descs[ch["tool_id"]])) if ch else 0
                kind = "functionally similar distractor (desc Jaccard >= 0.3)" if j >= 0.3 else "dissimilar distractor"
                tax[f"{name} | {e['track']} | wrong_tool | {kind} | BM25 {'right' if T[i].get('lex_agrees') else 'wrong'}"] += 1
            else:
                kind = T[i].get("nocall_kind") if e["label"] == "no_call" else ("BM25 right" if T[i].get("lex_agrees") else "BM25 wrong")
                tax[f"{name} | {e['track']} | {o} | {kind}"] += 1
    # possibly ambiguous NO_CALL labels: every strong router (3 SFT seeds + 7B [+ Kimi]) calls the SAME tool
    strong = sft + runs["Qwen2.5-7B"] + (runs["Kimi K3.1"] if kc else [])
    amb = [i for i in ids if items[i]["label"] == "no_call" and len({rr[i]["pred"] for rr in strong}) == 1 and strong[0][i]["pred"] not in ("NO_CALL", "INVALID")]
    pos_acc = collections.defaultdict(list)
    for i in ids:
        e = items[i]
        if e["label"] == "tool" and e["k"] == 10:
            gp = next(j for j, c_ in enumerate(e["candidates"]) if c_["tool_id"] in e["gold"])
            pos_acc[("first3" if gp < 3 else ("mid4" if gp < 7 else "last3"))].append(i)
    F3 = {"reference": ref, "agreement_sft_majority_vs_ref": dict(cats), "agreement_by_track": {k: dict(v) for k, v in by_track.items()},
          "failure_taxonomy": dict(tax.most_common()),
          "possibly_ambiguous_nocall_labels": {"n": len(amb), "by_kind": dict(collections.Counter(T[i]["nocall_kind"] + "|" + items[i]["track"] for i in amb)),
                                               "rule": "NO_CALL label, but every strong router (SFT x3, 7B" + (", Kimi" if kc else "") + ") calls the same tool: PROVISIONAL flag, not a relabel"},
          "gold_position_accuracy_k10": {name: {b: round(float(np.mean([correct_vec(rr, items, v).mean() for rr in runs[name]])), 4) for b, v in pos_acc.items()}
                                         for name in runs},
          "gold_position_bucket_n": {b: len(v) for b, v in pos_acc.items()}}
    pert = {e["id"]: e for e in map(json.loads, open(PT / "f_perturb.jsonl"))}
    PE = {}
    for m, name, base_rows in (("fbase", "Base", runs["Base"][0]), ("sft42", "SFT s42", runs["SFT"][0]), ("g42", "GRPO s42", runs["GRPO"][0]),
                               ("gD050", "SFT+GRPO", runs["SFT+GRPO"][0]), ("Qwen2.5-7B-Instruct", "Qwen2.5-7B", runs["Qwen2.5-7B"][0])):
        rr = load((R / "shared7b/sealed/fpert7b." if name == "Qwen2.5-7B" else R / "f1/sealed/fpert.") .__str__() + f"{m}.R_name.confirm.jsonl")
        if not rr:
            continue
        for v in ("name_mask", "permute", "lexdrop"):
            pv = [f"{i}::{v}" for i in prim]
            d = correct_vec(rr, pert, pv) - correct_vec(base_rows, items, prim)
            dm, ci = boot(d)
            PE[f"{name} | {v}"] = {"original": round(float(correct_vec(base_rows, items, prim).mean()), 4),
                                   "perturbed": round(float(correct_vec(rr, pert, pv).mean()), 4), "delta": dm, "ci95": ci}
            hv = [f"{i}::{v}" for i in ids if items[i]["track"] == "hard"]
            PE[f"{name} | {v} | hard"] = {"perturbed": round(float(correct_vec(rr, pert, hv).mean()), 4),
                                          "original": round(float(correct_vec(base_rows, items, [h.split('::')[0] for h in hv]).mean()), 4)}
    F3["perturbations_primary"] = PE
    OUT["F3"] = F3
    # audit packet (deferred): ids only
    pk = {"decision": "D-081", "status": "DEFERRED, NOT ANNOTATED (0 human labels)",
          "flags": {"possibly_ambiguous_nocall": amb,
                    "sft_correct_ref_wrong": [i for i in ids if sft_maj[i] and not ref_ok[i]][:400],
                    "ref_correct_sft_wrong": [i for i in ids if ref_ok[i] and not sft_maj[i]][:400],
                    "shared_failures": [i for i in ids if not sft_maj[i] and not ref_ok[i]][:400]},
          "reference": ref}
    (ROOT / "paper1-post-training/annotation/pt_f_flags.json").write_text(json.dumps(pk, indent=1) + "\n")
    # ------------------------------------------------------------------ F4 accuracy-latency-cost
    thr = window_throughput(R / "f1/local.log")
    lat_items = {e["id"]: e for e in map(json.loads, open(PT / "f_latency.jsonl"))}
    F4 = {"throughput_batched_rows_per_s": thr, "latency_single_stream_ms": {}}
    for m, name in (("fbase", "Base"), ("sft42", "SFT s42"), ("g42", "GRPO s42")):
        rr = load(R / "f1/sealed" / f"flat.{m}.R_name.confirm.jsonl")
        if rr:
            L = [1000 * rr[i]["latency_a"] for i in lat_items]
            F4["latency_single_stream_ms"][name] = {"p50": round(float(np.percentile(L, 50)), 1), "p95": round(float(np.percentile(L, 95)), 1),
                                                    "p99": round(float(np.percentile(L, 99)), 1),
                                                    "p50_by_k": {str(K): round(float(np.percentile([1000 * rr[i]["latency_a"] for i in lat_items if lat_items[i]["k"] == K], 50)), 1) for K in (5, 10, 20, 50, 100)},
                                                    "mean_prompt_tokens": round(statistics.mean(rr[i]["n_prompt"] for i in lat_items), 1),
                                                    "mean_output_tokens": round(statistics.mean(rr[i]["n_out"] for i in lat_items), 2)}
    r7 = load(R / "shared7b/sealed/flat7b.Qwen2.5-7B-Instruct.R_name.confirm.jsonl")
    if r7:
        L = [1000 * r7[i]["latency_a"] for i in lat_items]
        F4["latency_single_stream_ms"]["Qwen2.5-7B (shared service)"] = {"p50": round(float(np.percentile(L, 50)), 1), "p95": round(float(np.percentile(L, 95)), 1),
                                                                         "p99": round(float(np.percentile(L, 99)), 1)}
    # cost model: local cost per 1,000 decisions = GPU $/h / (throughput req/s x 3600 x utilisation) x 1000
    tp = {"Base": thr.get("fpert:fbase", {}).get("rows_per_s"), "SFT s42": thr.get("fpert:sft42", {}).get("rows_per_s"),
          "GRPO s42": thr.get("fpert:g42", {}).get("rows_per_s"), "SFT+GRPO (merged)": thr.get("fpert:gD050", {}).get("rows_per_s"),
          # indicative only: the shared 7B service (other users, 16 client workers) on the 1,688 confirm prompts (R1, 2026-12-25)
          "Qwen2.5-7B (shared service, indicative)": 17.6}
    tps = {"Base": thr.get("fscale:fbase", {}).get("rows_per_s"), "SFT s42": thr.get("fscale:sft42", {}).get("rows_per_s"),
           "GRPO s42": thr.get("fscale:g42", {}).get("rows_per_s")}
    grid = {}
    for name, t in tp.items():
        if not t:
            continue
        grid[name] = {f"${p:.2f}/h @ {int(u * 100)}% util": round(p / (3600 * t * u) * 1000, 5) for p in (0.25, 0.5, 1.0, 2.0) for u in (0.1, 0.3, 1.0)}
    F4["cost_model"] = {"formula": "USD per 1,000 decisions = GPU price per hour / (measured batched throughput [req/s] x 3600 x utilisation) x 1000",
                        "throughput_req_per_s_paper1_prompts": tp, "throughput_req_per_s_scale_prompts_mixed_k": tps,
                        "assumptions": {"gpu": "one RTX 3090 24 GB (measured); prices are assumptions: $0.25/h (owned / community cloud), "
                                               "$0.50/h, $1.00/h (on-demand 24 GB class), $2.00/h (premium)", "utilisation": "10% / 30% / 100% of the measured batched throughput"},
                        "per_1000_usd": grid,
                        "kimi_measured_p1b_usd_per_1000": 4.4817, "kimi_estimated_paper1_confirm_usd_per_1000": round(6.13 / 1.688, 3),
                        "kimi_price_note": "estimated at Kimi K3 standard prices (K3.1 not in the AWS Price List); not an invoice amount"}
    acc = {n: F1["methods"][n]["mean"] for n in F1["methods"]}
    ref_cost = {"Base": grid.get("Base", {}).get("$0.50/h @ 30% util"), "SFT": grid.get("SFT s42", {}).get("$0.50/h @ 30% util"),
                "GRPO": grid.get("GRPO s42", {}).get("$0.50/h @ 30% util"), "SFT+GRPO": grid.get("SFT+GRPO (merged)", {}).get("$0.50/h @ 30% util"),
                "Qwen2.5-7B": grid.get("Qwen2.5-7B (shared service, indicative)", {}).get("$0.50/h @ 30% util")}
    pts = {n: {"accuracy": acc[n], "usd_per_1000_ref": ref_cost.get(n)} for n in acc if ref_cost.get(n) is not None}
    if "Kimi K3.1" in acc:
        kcost = round(1000 * sum(v["cost_usd"] or 0 for v in kc.values()) / len(kc), 3)     # measured tokens x Kimi K3 prices
        F4["cost_model"]["kimi_measured_paper1_confirm_usd_per_1000"] = kcost
        pts["Kimi K3.1"] = {"accuracy": acc["Kimi K3.1"], "usd_per_1000_ref": kcost}
        L = [kc[i]["latency_ms"] for i in ids]
        Tt = [kc[i]["total_ms"] for i in ids]
        F4["kimi_latency_paper1_confirm"] = {"p50": float(np.percentile(L, 50)), "p95": float(np.percentile(L, 95)), "p99": float(np.percentile(L, 99)),
                                             "total_p50": float(np.percentile(Tt, 50)), "total_p95": float(np.percentile(Tt, 95)), "total_p99": float(np.percentile(Tt, 99))}
        for name in runs:   # all-1,688 joint accuracy per method (seed mean)
            F1["methods"][name]["all_1688_mean"] = round(float(np.mean([correct_vec(rr, items, ids).mean() for rr in runs[name]])), 4)
    for n, v in pts.items():
        v["pareto"] = not any(o["accuracy"] >= v["accuracy"] and o["usd_per_1000_ref"] <= v["usd_per_1000_ref"] and
                              (o["accuracy"] > v["accuracy"] or o["usd_per_1000_ref"] < v["usd_per_1000_ref"]) for m, o in pts.items() if m != n)
    F4["pareto_accuracy_vs_cost_ref_0.50_per_h_30pct"] = pts
    if kp:   # Kimi on the SAME 200 latency items (D-080 run: Tool-ID prompt, concurrency 4): descriptive
        L = [kp[i]["latency_ms"] for i in lat_items]
        Tt = [kp[i]["total_ms"] for i in lat_items]
        F4["kimi_latency_same_items_descriptive"] = {"latency_ms_p50": float(np.percentile(L, 50)), "p95": float(np.percentile(L, 95)),
                                                     "p99": float(np.percentile(L, 99)), "total_ms_p50": float(np.percentile(Tt, 50)),
                                                     "total_ms_p95": float(np.percentile(Tt, 95)),
                                                     "usd_per_1000": round(1000 * sum(kp[i]["cost_usd"] for i in lat_items) / len(lat_items), 3)}
    OUT["F4"] = F4
    (ROOT / "results/PT_F_comparison.json").write_text(json.dumps(OUT, indent=1) + "\n")
    # ------------------------------------------------------------------ figures
    FIG = ROOT / "reports/figures"
    Ks = [5, 10, 20, 50, 100]
    S = [{"label": n, "x": Ks, "y": [F2["methods"][n][str(K)]["joint"] for K in Ks], "mode": "both"} for n in F2["methods"]]
    S += [{"label": n, "x": Ks, "y": [F2["descriptive_tool_id_prompt"][n][str(K)]["joint"] for K in Ks], "mode": "both", "dash": True}
          for n in F2["descriptive_tool_id_prompt"]]
    plot(S, FIG / "pt_f_scalability.svg", "Candidate-set scalability: Baseline scale benchmark (300 requests at every K); solid = Paper 1 name interface, dashed = Tool-ID prompt (D-080)",
         "number of candidate tools K (log scale)", "joint routing accuracy", xlog=True, ylim=(0.3, 1.0))
    S = [{"label": n + (" (Pareto)" if v["pareto"] else ""), "x": [v["usd_per_1000_ref"]], "y": [v["accuracy"]], "mode": "scatter", "text": [n]} for n, v in pts.items()]
    if "Kimi K3.1" not in pts:
        S.append({"label": "Kimi K3.1: accuracy on these items NOT measured (estimated $3.63 / 1k)", "x": [3.63], "y": [0.85], "mode": "scatter",
                  "text": ["Kimi: not measured"], "color": "#999"})
    plot(S, FIG / "pt_f_accuracy_cost.svg", "Paper 1 confirm (1,388 primary items): accuracy vs estimated cost per 1,000 decisions (local: $0.50 per GPU-h, 30% utilisation)",
         "USD per 1,000 routing decisions (log scale)", "joint routing accuracy", xlog=True, ylim=(0.84, 1.0))
    lat = {"Base": F4["latency_single_stream_ms"].get("Base", {}).get("p50"), "SFT": F4["latency_single_stream_ms"].get("SFT s42", {}).get("p50"),
           "GRPO": F4["latency_single_stream_ms"].get("GRPO s42", {}).get("p50"),
           "Qwen2.5-7B": F4["latency_single_stream_ms"].get("Qwen2.5-7B (shared service)", {}).get("p50"),
           "Kimi K3.1": (F4.get("kimi_latency_paper1_confirm") or {}).get("p50")}
    S = [{"label": f"{n} ({'$%.4f' % pts[n]['usd_per_1000_ref'] if n in pts else 'n/a'} per 1k)", "x": [lat[n]], "y": [acc[n]], "mode": "scatter", "text": [n]}
         for n in lat if lat[n] and n in acc]
    plot(S, FIG / "pt_f_accuracy_latency.svg", "Paper 1 confirm (1,388 primary items): accuracy vs P50 latency (legend: estimated cost per 1,000 decisions)",
         "P50 latency, ms (log scale; local single stream vs Bedrock)", "joint routing accuracy", xlog=True, ylim=(0.88, 1.0))
    print(json.dumps({"F1": {k: (v["mean"], v["joint_per_seed"]) for k, v in F1["methods"].items()},
                      "F2_K100": {k: v["100"]["joint"] for k, v in F2["methods"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
