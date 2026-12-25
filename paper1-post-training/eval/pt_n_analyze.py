"""Paper 1 / N3-N5 (D-085, D-086): freeze and analysis of the hard-negative SFT and GRPO pilot window (CPU).

  python paper1-post-training/eval/pt_n_analyze.py --freeze     # after the window's dev selections, before reading sealed files
  python paper1-post-training/eval/pt_n_analyze.py              # -> results/PT_N_comparison.json, reports/figures/pt_n_*.svg
Arms: base, S-conv (original SFT), G-conv (original GRPO from base), S-ctrl / S-HN / S-HN-cur (N3, dev-selected),
S-HN merged (= the GRPO starting point), G-uni / G-dyn / G-anchor (N4, from S-HN, dev-selected).
Sealed evaluation: N2 eval (600 requests x K = 5..100; tracks seen / unseen_tool / unseen_family / nocall). Descriptive,
already-analysed references on identical items: Paper 1 confirm hard (300) and Baseline scale K = 50 / 100 (600), with
the existing Kimi K3.1 predictions. Paired comparisons: cluster bootstrap by request (4,000, seed 0).
Gate mapping (pre-registered in PT_N1_method_proposal.md; operationalised here before reading sealed outputs):
  G1 difficult routing  N2 eval, all tool items (every candidate set is hard-negative constructed)   >= +3 pp, CI > 0
  G2 large K            N2 eval, K = 50 and 100 pooled                                              CI > 0
  G3 no degradation     N2 eval NO_CALL track and K = 5 seen-tool items                              lower bound > -1 pp
  G4 signal use         train logs: informative groups per step vs G-uni
  G5 generalisation     N2 eval unseen_tool and unseen_family tracks                                Δ >= 0, lower bound > -2 pp
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import evalx as X  # noqa: E402
from routing.svgplot import plot  # noqa: E402

D = ROOT / "results/pt_runs/n4"
FREEZE = ROOT / "results/PT_N_freeze.json"
N2 = ROOT / "data/processed/pt/n2"
BED = Path("/Volumes/kingston/paper/model-serving/bedrock-runtime/results/tool_routing")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sel(stage):
    p = D / f"sel_{stage}.txt"
    return p.read_text().strip() if p.exists() else None


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


def cv(rows, items, ids):
    return np.array([int(X.correct(X.outcome_x(rows[i]["pred"], items[i]))) for i in ids])


def cboot(d, cl, B=4000, seed=0):
    keys = {}
    cid = np.array([keys.setdefault(c, len(keys)) for c in cl])
    G = len(keys)
    s, n = np.bincount(cid, weights=d, minlength=G), np.bincount(cid, minlength=G).astype(float)
    dr = np.random.default_rng(seed).integers(0, G, size=(B, G))
    m = s[dr].sum(1) / n[dr].sum(1)
    return round(float(d.mean()), 4), [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        if FREEZE.exists():
            raise SystemExit("freeze exists; never rewritten")
        F = {"decision": "D-086", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "selections": json.loads((D / "selections.json").read_text()), "sealed": json.loads((D / "sealed/SEALED.json").read_text()),
             "eval_sha256": sha(N2 / "eval.jsonl"), "code_sha256": sha(Path(__file__)), "gates": "PT_N1_method_proposal.md + docstring mapping"}
        FREEZE.write_text(json.dumps(F, indent=1) + "\n")
        print("frozen", F["frozen_utc"], [(s["stage"], s["selected"]) for s in F["selections"]])
        return 0
    F = json.loads(FREEZE.read_text())
    for n, v in F["sealed"].items():
        assert sha(D / "sealed" / n) == v["sha256"], f"sealed file changed: {n}"
    assert F["eval_sha256"] == sha(N2 / "eval.jsonl")
    arms = {"Base": "n3sft", "S-conv": "sftconv", "G-conv": "grpoconv", "S-ctrl": sel("n3_ctrl"), "S-HN": sel("n3_hn"), "S-HN-cur": sel("n3_cur"),
            "S-HN (merged; GRPO start)": "n4grpo", "G-uni": sel("n4_uni"), "G-dyn": sel("n4_dyn"), "G-anchor": sel("n4_anchor")}
    arms = {k: v for k, v in arms.items() if v}
    OUT = {"decision": "D-086", "status": "PILOT (one seed); exploratory", "arms": arms, "freeze": F["frozen_utc"]}
    # ------------------------------------------------------------------ dev curves (selection data)
    dev = {e["id"]: e for e in map(json.loads, open(N2 / "dev.jsonl"))}
    OUT["dev_joint"] = {}
    for p in sorted(D.glob("n2dev.*.R_name.dev.jsonl")):
        rr = load(p)
        OUT["dev_joint"][p.name.split(".")[1]] = round(float(cv(rr, dev, sorted(dev)).mean()), 4)
    OUT["selections"] = F["selections"]
    # ------------------------------------------------------------------ sealed N2 eval
    ev = {e["id"]: e for e in map(json.loads, open(N2 / "eval.jsonl"))}
    ids = sorted(ev)
    req = lambda i: ev[i]["provenance"]["pid"]  # noqa: E731
    R = {k: load(D / "sealed" / f"final_eval.{m}.R_name.eval.jsonl") for k, m in arms.items()}
    R = {k: v for k, v in R.items() if v and all(i in v for i in ids)}
    res = {}
    for name, rr in R.items():
        d = {"all": X.summarize([X.outcome_x(rr[i]["pred"], ev[i]) for i in ids], [ev[i]["label"] for i in ids])}
        for tr in ("seen_tool", "unseen_tool", "unseen_family", "nocall"):
            ii = [i for i in ids if ev[i]["track"] == tr]
            d[tr] = round(float(cv(rr, ev, ii).mean()), 4)
        for K in (5, 10, 20, 50, 100):
            ii = [i for i in ids if ev[i]["k"] == K]
            s = X.summarize([X.outcome_x(rr[i]["pred"], ev[i]) for i in ii], [ev[i]["label"] for i in ii])
            d[f"K{K}"] = {"joint": s["joint_accuracy"], "no_call": s["no_call_accuracy"], "wrong_tool_rate": s["wrong_tool_rate"]}
        for fl in (True, False):
            ii = [i for i in ids if ev[i]["provenance"]["flag_ambiguous"] is fl and ev[i]["label"] == "tool"]
            d[f"tool_items_flagged_{fl}"] = {"n": len(ii), "acc": round(float(cv(rr, ev, ii).mean()), 4)}
            ii = [i for i in ids if ev[i]["provenance"]["flag_ambiguous"] is fl]
            d[f"all_items_flagged_{fl}"] = {"n": len(ii), "acc": round(float(cv(rr, ev, ii).mean()), 4)}
        # position sensitivity: accuracy by relative gold position (tool items), K = 20 and 100 (order is random per item)
        for K in (20, 100):
            q = collections.defaultdict(list)
            for i in ids:
                e = ev[i]
                if e["label"] == "tool" and e["k"] == K:
                    gp = next(j for j, c in enumerate(e["candidates"]) if c["tool_id"] in e["gold"]) / (K - 1)
                    q["first_quarter" if gp < .25 else ("last_quarter" if gp >= .75 else "middle")].append(int(X.correct(X.outcome_x(rr[i]["pred"], e))))
            d[f"gold_position_K{K}"] = {b: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for b, v in q.items()}
        res[name] = d
    OUT["n2_eval"] = res
    # semantic-confusion taxonomy on N2 eval (N1 method): is the chosen wrong tool the most gold-similar distractor?
    sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
    import pt_n1_failure as N1
    E = N1.emb()
    OUT["n2_eval_near_miss"] = {name: {f"K{K}": N1.analyse_errors(name, rr, {i: e for i, e in ev.items() if e["k"] == K}, E) for K in (5, 20, 100)}
                                for name, rr in R.items()}

    def pair(x, y, f):
        ii = [i for i in ids if f(ev[i])]
        dm, ci = cboot(cv(R[x], ev, ii) - cv(R[y], ev, ii), [req(i) for i in ii])
        return {"delta": dm, "ci95": ci, "n": len(ii)}
    P = {}
    tool = lambda e: e["label"] == "tool"  # noqa: E731
    for x, y in (("S-HN", "S-ctrl"), ("S-HN-cur", "S-HN"), ("S-HN", "S-conv"), ("S-ctrl", "S-conv"), ("G-uni", "S-HN (merged; GRPO start)"),
                 ("G-dyn", "S-HN (merged; GRPO start)"), ("G-anchor", "S-HN (merged; GRPO start)"), ("G-dyn", "G-uni"), ("G-anchor", "G-uni"),
                 ("S-HN", "Base"), ("G-conv", "Base")):
        if x in R and y in R:
            P[f"{x} - {y}"] = {"all": pair(x, y, lambda e: True), "tool_items": pair(x, y, tool),
                               "K50_100": pair(x, y, lambda e: e["k"] in (50, 100)), "nocall": pair(x, y, lambda e: e["track"] == "nocall"),
                               "K5_seen": pair(x, y, lambda e: e["k"] == 5 and e["track"] == "seen_tool"),
                               "unseen_tool": pair(x, y, lambda e: e["track"] == "unseen_tool"),
                               "unseen_family": pair(x, y, lambda e: e["track"] == "unseen_family")}
    OUT["paired_n2_eval"] = P
    # gates: best GRPO (by dev) vs strongest matched-data SFT (by dev)
    sft_best = max(("S-HN", "S-ctrl"), key=lambda k: OUT["dev_joint"].get(arms.get(k), -1)) if "S-HN" in arms and "S-ctrl" in arms else None
    grpo_cands = [k for k in ("G-uni", "G-dyn", "G-anchor") if k in arms]
    grpo_best = max(grpo_cands, key=lambda k: OUT["dev_joint"].get(arms[k], -1)) if grpo_cands else None
    G = {"primary": f"{grpo_best} vs {sft_best} (chosen on dev)"}
    if grpo_best in R and sft_best in R:
        g1 = pair(grpo_best, sft_best, tool)
        g2 = pair(grpo_best, sft_best, lambda e: e["k"] in (50, 100))
        g3a, g3b = pair(grpo_best, sft_best, lambda e: e["track"] == "nocall"), pair(grpo_best, sft_best, lambda e: e["k"] == 5 and e["track"] == "seen_tool")
        g5a, g5b = pair(grpo_best, sft_best, lambda e: e["track"] == "unseen_tool"), pair(grpo_best, sft_best, lambda e: e["track"] == "unseen_family")
        G.update(G1={**g1, "pass": g1["delta"] >= 0.03 and g1["ci95"][0] > 0}, G2={**g2, "pass": g2["ci95"][0] > 0},
                 G3={"nocall": g3a, "k5_seen": g3b, "pass": g3a["ci95"][0] > -0.01 and g3b["ci95"][0] > -0.01},
                 G5={"unseen_tool": g5a, "unseen_family": g5b, "pass": all(x["delta"] >= 0 and x["ci95"][0] > -0.02 for x in (g5a, g5b))})
        dg = pair("S-HN", "S-ctrl", tool) if "S-HN" in R and "S-ctrl" in R else None
        G["data_effect_S-HN_vs_S-ctrl_tool_items"] = dg
    OUT["gates"] = G
    # ------------------------------------------------------------------ descriptive references on identical earlier items (+ Kimi)
    ref = {}
    for tag, items_file, kimi_run in (("fhard", N2 / "final_confirm_hard.jsonl", "20261225T174347Z-56167f"),
                                      ("fscale", N2 / "final_scale_k50_100.jsonl", "20261225T180404Z-f9e597")):
        it = {e["id"]: e for e in map(json.loads, open(items_file))}
        ii = sorted(it)
        kr = {}
        kp = BED / kimi_run / "results.jsonl"
        if kp.exists():
            for r in map(json.loads, open(kp)):
                if r["ok"]:
                    kr[r["id"]] = {"pred": r["pred"]}
        block = {}
        for name, m in list(arms.items()) + [("Kimi K3.1", None)]:
            rr = kr if m is None else load(D / "sealed" / f"final_{tag}.{m}.R_name.confirm.jsonl")
            if rr and all(i in rr for i in ii):
                block[name] = {"all": round(float(cv(rr, it, ii).mean()), 4)}
                if tag == "fscale":
                    for K in (50, 100):
                        block[name][f"K{K}"] = round(float(cv(rr, it, [i for i in ii if it[i]["k"] == K]).mean()), 4)
        ref[tag] = block
    OUT["descriptive_identical_items"] = ref
    # ------------------------------------------------------------------ training compute and signal (node logs)
    cache = D / "node_logs"
    cache.mkdir(exist_ok=True)
    for src, dst in (("ckpt/pt/n3/hn/run_summary.json", "hn.json"), ("ckpt/pt/n3/ctrl/run_summary.json", "ctrl.json"), ("ckpt/pt/n3/cur/run_summary.json", "cur.json"),
                     ("ckpt/pt/n4/uni/train_log.jsonl", "uni.log"), ("ckpt/pt/n4/dyn/train_log.jsonl", "dyn.log"), ("ckpt/pt/n4/anchor/train_log.jsonl", "anchor.log")):
        if not (cache / dst).exists():
            subprocess.run(["scp", "-q", f"gpu-node-1:grpo-tool-calling/{src}", str(cache / dst)], capture_output=True, stdin=subprocess.DEVNULL)
    TC = {}
    for k in ("hn", "ctrl", "cur"):
        p = cache / f"{k}.json"
        if p.exists():
            s = json.loads(p.read_text())
            TC[f"SFT {k}"] = {"train_s": s["train_s"], "s_per_step": s["s_per_step"], "peak_reserved_gb": s["gpu_max_reserved_gb"], "examples": s["samples_seen"],
                              "eval_loss": [round(e.get("eval_val_dev_loss", 0), 4) for e in s.get("eval_log", [])]}
    for k in ("uni", "dyn", "anchor"):
        p = cache / f"{k}.log"
        if p.exists():
            L = [json.loads(l) for l in open(p)]
            TC[f"GRPO {k}"] = {"steps": len(L), "train_s": round(sum(r["t_step_s"] for r in L), 1), "s_per_step": round(statistics.mean(r["t_step_s"] for r in L), 2),
                               "rollouts_generated": sum(r.get("drawn_groups", r["groups"]) * 8 for r in L), "rollouts_trained": sum(r["groups"] * 8 for r in L),
                               "informative_groups_per_step_drawn": round(statistics.mean(r.get("informative_drawn", 0) for r in L), 2),
                               "informative_groups_per_step_trained": round(statistics.mean(r["groups"] - r["zero_variance_groups"] for r in L), 2),
                               "anchored_groups_per_step": round(statistics.mean(r.get("anchored_groups", 0) for r in L), 2),
                               "reward_mean_first10_last10": [round(statistics.mean(r["reward_mean"] for r in L[:10]), 3), round(statistics.mean(r["reward_mean"] for r in L[-10:]), 3)],
                               "kl_last10": round(statistics.mean(r["kl_per_token"] for r in L[-10:]), 5), "entropy_first_last": [L[0]["entropy_est"], L[-1]["entropy_est"]],
                               "valid_rate_min": min(r["valid_rate"] for r in L), "peak_reserved_gb": max(r["gpu_max_reserved_gb"] or 0 for r in L)}
    for k, v in TC.items():
        if k.startswith("GRPO"):
            v["informative_trained_per_gpu_minute"] = round(v["informative_groups_per_step_trained"] / v["s_per_step"] * 60, 2)
            v["informative_drawn_per_gpu_minute"] = round(v["informative_groups_per_step_drawn"] / v["s_per_step"] * 60, 2)
    # dev accuracy over training progress (selection data)
    OUT["dev_progress"] = {arm: {st: OUT["dev_joint"].get(f"{pre}{st}") for st in ("025", "050", "075")} for arm, pre in (("uni", "uni"), ("dyn", "dyn"), ("anchor", "anc"))}
    OUT["dev_progress"].update({arm: {st: OUT["dev_joint"].get(f"{arm}{st}") for st in ("124", "186", "248")} for arm in ("hn", "ctrl", "cur")})
    OUT["training"] = TC
    if "GRPO uni" in TC:
        for k in ("dyn", "anchor"):
            if f"GRPO {k}" in TC:
                G[f"G4_{k}"] = {"informative_trained_per_step": TC[f"GRPO {k}"]["informative_groups_per_step_trained"],
                                "vs_uni": TC["GRPO uni"]["informative_groups_per_step_trained"],
                                "pass": TC[f"GRPO {k}"]["informative_groups_per_step_trained"] > TC["GRPO uni"]["informative_groups_per_step_trained"]}
    (ROOT / "results/PT_N_comparison.json").write_text(json.dumps(OUT, indent=1) + "\n")
    FIG = ROOT / "reports/figures"
    S = [{"label": n, "x": [5, 10, 20, 50, 100], "y": [res[n][f"K{K}"]["joint"] for K in (5, 10, 20, 50, 100)], "mode": "both"} for n in res]
    plot(S, FIG / "pt_n_scalability.svg", "N2 sealed eval (600 requests, hard-negative candidates): joint accuracy vs K", "K (log scale)",
         "joint accuracy", xlog=True, ylim=(0.3, 1.0))
    print(json.dumps({"n2_eval_all": {k: v["all"]["joint_accuracy"] for k, v in res.items()}, "gates": G}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
