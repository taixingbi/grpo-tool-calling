"""Paper 1 / N4-G (D-087): freeze and analysis of the completed registered GRPO pilot (CPU).

  python paper1-post-training/eval/pt_n4g_analyze.py --freeze   # after the window's dev selections, before reading eval outputs
  python paper1-post-training/eval/pt_n4g_analyze.py            # -> results/PT_N4G_comparison.json, reports/figures/pt_n4g_*.svg
Arms (all one seed):
  S-HN start   n4grpo (ckpt/pt/n3/hn_merged = hn248 merged; served as the base model in window n4g): PRIMARY reference,
               identical weights and serving path to the GRPO initialisation
  S-HN LoRA    hn248 (window n4, results/pt_runs/n4): consistency check of the merge; S-ctrl, S-conv, Base: context
  G-uni / G-dyn / G-anchor   dev-selected among step025 / step050 / last (pt_r_select rule)
Evaluation: the N2 eval split (600 requests x K = 5, 10, 20, 50, 100). It was inspected in D-086, so it is NOT a sealed
confirmatory set any more: this is the registered pilot comparison only. CIs: cluster bootstrap by request (4,000, seed 0).
Gates (PT_N1_method_proposal.md, the operationalisation of pt_n_analyze.py, unchanged), primary = best GRPO arm by dev vs
the strongest matched-data SFT by dev (S-HN; measured as the merged start n4grpo):
  G1 tool items >= +3 pp, CI > 0;  G2 K = 50 + 100 CI > 0;  G3 NO_CALL track and K = 5 seen: lower bound > -1 pp;
  G4 mixed-group ratio of trained groups > G-uni (train logs);  G5 unseen-tool / unseen-family: delta >= 0, lower bound > -2 pp.
Secondary (registered in D-087 before reading eval outputs; not gates): correct-tool accuracy on tool items and NO_CALL
accuracy reported separately; missed-call / wrong-tool / unnecessary-call rates; "tool selection improves without
sacrificing NO_CALL" = tool-item delta CI > 0 and NO_CALL-item delta lower bound > -1 pp; unflagged items as sensitivity.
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
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from routing.svgplot import plot  # noqa: E402

D = ROOT / "results/pt_runs/n4g"
D0 = ROOT / "results/pt_runs/n4"
FREEZE = ROOT / "results/PT_N4G_freeze.json"
N2 = ROOT / "data/processed/pt/n2"
BED = Path("/Volumes/kingston/paper/model-serving/bedrock-runtime/results/tool_routing")
START = "S-HN start"
GRPO = ("G-uni", "G-dyn", "G-anchor")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sel(stage):
    p = D / f"sel_{stage}.txt"
    return p.read_text().strip() if p.exists() else None


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


def oc(rows, items, ids):
    return [X.outcome_x(rows[i]["pred"], items[i]) for i in ids]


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
        F = {"decision": "D-087", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "selections": json.loads((D / "selections.json").read_text()), "sealed": json.loads((D / "sealed/SEALED.json").read_text()),
             "eval_sha256": sha(N2 / "eval.jsonl"), "code_sha256": sha(Path(__file__)),
             "primary_reference": "n4grpo (S-HN merged start)", "gates": "PT_N1_method_proposal.md + docstring mapping (unchanged)"}
        FREEZE.write_text(json.dumps(F, indent=1) + "\n")
        print("frozen", F["frozen_utc"], [(s["stage"], s["selected"]) for s in F["selections"]])
        return 0
    F = json.loads(FREEZE.read_text())
    for n, v in F["sealed"].items():
        assert sha(D / "sealed" / n) == v["sha256"], f"eval output changed after freeze: {n}"
    assert F["eval_sha256"] == sha(N2 / "eval.jsonl")
    code_changed = F["code_sha256"] != sha(Path(__file__))   # recorded, not hidden: any post-freeze fix is listed in the report
    arms = {START: (D, "n4grpo"), "G-uni": (D, sel("n4_uni")), "G-dyn": (D, sel("n4_dyn")), "G-anchor": (D, sel("n4_anchor")),
            "S-HN LoRA": (D0, "hn248"), "S-ctrl": (D0, "ctrl248"), "S-conv": (D0, "sftconv"), "Base": (D0, "n3sft")}
    arms = {k: v for k, v in arms.items() if v[1]}
    OUT = {"decision": "D-087", "status": "PILOT (one seed); exploratory; N2 eval previously inspected (not confirmatory)",
           "arms": {k: v[1] for k, v in arms.items()}, "freeze": F["frozen_utc"], "selections": F["selections"],
           "analysis_code_changed_after_freeze": code_changed}
    dev = {e["id"]: e for e in map(json.loads, open(N2 / "dev.jsonl"))}
    OUT["dev_joint"] = {}
    for p in sorted(D.glob("n2dev.*.R_name.dev.jsonl")):
        rr = load(p)
        o = oc(rr, dev, sorted(dev))
        s = X.summarize(o, [dev[i]["label"] for i in sorted(dev)])
        OUT["dev_joint"][p.name.split(".")[1]] = {"joint": s["joint_accuracy"], "tool": s["correct_tool_accuracy"], "no_call": s["no_call_accuracy"]}
    # ------------------------------------------------------------------ N2 eval
    ev = {e["id"]: e for e in map(json.loads, open(N2 / "eval.jsonl"))}
    ids = sorted(ev)
    req = lambda i: ev[i]["provenance"]["pid"]  # noqa: E731
    R = {k: load(d / "sealed" / f"final_eval.{m}.R_name.eval.jsonl") for k, (d, m) in arms.items()}
    R = {k: v for k, v in R.items() if v and all(i in v for i in ids)}
    res = {}
    for name, rr in R.items():
        dd = {"all": X.summarize(oc(rr, ev, ids), [ev[i]["label"] for i in ids])}
        for tr in ("seen_tool", "unseen_tool", "unseen_family", "nocall"):
            ii = [i for i in ids if ev[i]["track"] == tr]
            dd[tr] = round(float(np.mean([X.correct(o) for o in oc(rr, ev, ii)])), 4)
        for K in (5, 10, 20, 50, 100):
            ii = [i for i in ids if ev[i]["k"] == K]
            s = X.summarize(oc(rr, ev, ii), [ev[i]["label"] for i in ii])
            dd[f"K{K}"] = {k: s[k] for k in ("joint_accuracy", "correct_tool_accuracy", "no_call_accuracy", "wrong_tool_rate", "false_negative_call_rate",
                                             "false_positive_call_rate")}
        for fl in (True, False):
            ii = [i for i in ids if ev[i]["provenance"]["flag_ambiguous"] is fl]
            s = X.summarize(oc(rr, ev, ii), [ev[i]["label"] for i in ii])
            dd[f"flagged_{fl}"] = {"n": len(ii), "joint": s["joint_accuracy"], "tool": s["correct_tool_accuracy"], "no_call": s["no_call_accuracy"]}
        for K in (20, 100):
            q = collections.defaultdict(list)
            for i in ids:
                e = ev[i]
                if e["label"] == "tool" and e["k"] == K:
                    gp = next(j for j, c in enumerate(e["candidates"]) if c["tool_id"] in e["gold"]) / (K - 1)
                    q["first_quarter" if gp < .25 else ("last_quarter" if gp >= .75 else "middle")].append(int(X.correct(X.outcome_x(rr[i]["pred"], e))))
            dd[f"gold_position_K{K}"] = {b: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for b, v in sorted(q.items())}
        res[name] = dd
    OUT["n2_eval"] = res
    import pt_n1_failure as N1
    E = N1.emb()
    OUT["n2_eval_near_miss"] = {name: {f"K{K}": N1.analyse_errors(name, rr, {i: e for i, e in ev.items() if e["k"] == K}, E) for K in (5, 20, 100)}
                                for name, rr in R.items()}

    def pair(x, y, f, what="correct"):
        ii = [i for i in ids if f(ev[i])]
        ox, oy = oc(R[x], ev, ii), oc(R[y], ev, ii)
        ind = (lambda o: X.correct(o)) if what == "correct" else (lambda o: o == what)
        dm, ci = cboot(np.array([int(ind(p)) - int(ind(q)) for p, q in zip(ox, oy)]), [req(i) for i in ii])
        return {"delta": dm, "ci95": ci, "n": len(ii)}
    tool = lambda e: e["label"] == "tool"  # noqa: E731
    noc = lambda e: e["label"] == "no_call"  # noqa: E731
    P = {}
    for x, y in [(g, START) for g in GRPO] + [("G-dyn", "G-uni"), ("G-anchor", "G-uni"), (START, "S-HN LoRA"), (START, "S-ctrl")] + \
            [(g, "S-ctrl") for g in GRPO] + [(g, "S-conv") for g in GRPO]:
        if x in R and y in R:
            P[f"{x} - {y}"] = {"all": pair(x, y, lambda e: True), "tool_items": pair(x, y, tool), "nocall_items": pair(x, y, noc),
                               "nocall_track": pair(x, y, lambda e: e["track"] == "nocall"),
                               "K50_100": pair(x, y, lambda e: e["k"] in (50, 100)),
                               "K50_100_tool": pair(x, y, lambda e: e["k"] in (50, 100) and tool(e)),
                               "K5_seen": pair(x, y, lambda e: e["k"] == 5 and e["track"] == "seen_tool"),
                               "unseen_tool": pair(x, y, lambda e: e["track"] == "unseen_tool"),
                               "unseen_family": pair(x, y, lambda e: e["track"] == "unseen_family"),
                               "missed_call_rate_tool_items": pair(x, y, tool, "missed_call"),
                               "wrong_tool_rate_tool_items": pair(x, y, tool, "wrong_tool"),
                               "unnecessary_call_rate_nocall_items": pair(x, y, noc, "unnecessary_call"),
                               "tool_items_unflagged": pair(x, y, lambda e: tool(e) and not e["provenance"]["flag_ambiguous"]),
                               "nocall_items_unflagged": pair(x, y, lambda e: noc(e) and not e["provenance"]["flag_ambiguous"]),
                               **{f"K{K}": pair(x, y, lambda e, K=K: e["k"] == K) for K in (5, 10, 20, 50, 100)}}
            t, n_ = P[f"{x} - {y}"]["tool_items"], P[f"{x} - {y}"]["nocall_items"]
            P[f"{x} - {y}"]["secondary_tool_up_without_nocall_loss"] = t["ci95"][0] > 0 and n_["ci95"][0] > -0.01
    OUT["paired_n2_eval"] = P
    # ------------------------------------------------------------------ gates
    dj = lambda k: OUT["dev_joint"].get(arms[k][1], {}).get("joint", -1) if k in arms else -1  # noqa: E731
    cands = [k for k in GRPO if k in R]
    best = max(cands, key=dj) if cands else None
    G = {"primary": f"{best} vs {START} (S-HN is the strongest matched-data SFT on dev: hn248 0.7167 vs ctrl248 0.6135, D-086)",
         "best_grpo_by_dev": best, "dev_joint": {k: dj(k) for k in cands + [START]}}
    if best:
        g = lambda f: pair(best, START, f)  # noqa: E731
        g1, g2 = g(tool), g(lambda e: e["k"] in (50, 100))
        g3a, g3b = g(lambda e: e["track"] == "nocall"), g(lambda e: e["k"] == 5 and e["track"] == "seen_tool")
        g5a, g5b = g(lambda e: e["track"] == "unseen_tool"), g(lambda e: e["track"] == "unseen_family")
        G.update(G1={**g1, "pass": g1["delta"] >= 0.03 and g1["ci95"][0] > 0}, G2={**g2, "pass": g2["ci95"][0] > 0},
                 G3={"nocall": g3a, "k5_seen": g3b, "pass": g3a["ci95"][0] > -0.01 and g3b["ci95"][0] > -0.01},
                 G5={"unseen_tool": g5a, "unseen_family": g5b, "pass": all(x["delta"] >= 0 and x["ci95"][0] > -0.02 for x in (g5a, g5b))})
    # ------------------------------------------------------------------ descriptive identical earlier items (+ Kimi, no new calls)
    ref = {}
    for tag, items_file, kimi_run in (("fhard", N2 / "final_confirm_hard.jsonl", "20261225T174347Z-56167f"),
                                      ("fscale", N2 / "final_scale_k50_100.jsonl", "20261225T180404Z-f9e597")):
        it = {e["id"]: e for e in map(json.loads, open(items_file))}
        ii = sorted(it)
        kr = {}
        kp = BED / kimi_run / "results.jsonl"
        if kp.exists():
            kr = {r["id"]: {"pred": r["pred"]} for r in map(json.loads, open(kp)) if r["ok"]}
        block = {}
        for name, dm in list(arms.items()) + [("Kimi K3.1", None)]:
            rr = kr if dm is None else load(dm[0] / "sealed" / f"final_{tag}.{dm[1]}.R_name.confirm.jsonl")
            if rr and all(i in rr for i in ii):
                s = X.summarize(oc(rr, it, ii), [it[i]["label"] for i in ii])
                block[name] = {"all": s["joint_accuracy"], "tool": s["correct_tool_accuracy"], "no_call": s["no_call_accuracy"]}
                if tag == "fscale":
                    for K in (50, 100):
                        block[name][f"K{K}"] = round(float(np.mean([X.correct(o) for o in oc(rr, it, [i for i in ii if it[i]["k"] == K])])), 4)
        ref[tag] = block
    OUT["descriptive_identical_items"] = ref
    # ------------------------------------------------------------------ training signal (node logs, fetched once)
    cache = D / "node_logs"
    cache.mkdir(exist_ok=True)
    for k in ("uni", "dyn", "anchor"):
        for src, dst in ((f"ckpt/pt/n4g/{k}/train_log.jsonl", f"{k}.log"), (f"ckpt/pt/n4g/{k}/run_summary.json", f"{k}.summary.json")):
            if not (cache / dst).exists():
                subprocess.run(["scp", "-q", f"gpu-node-1:grpo-tool-calling/{src}", str(cache / dst)], capture_output=True, stdin=subprocess.DEVNULL)
    for c in (16, 8, 4):
        if not (cache / f"preflight_c{c}.json").exists():
            subprocess.run(["scp", "-q", f"gpu-node-1:grpo-tool-calling/runs/pt_n4g_pf/preflight_c{c}.json", str(cache)], capture_output=True, stdin=subprocess.DEVNULL)
    OUT["preflight"] = {p.name: json.loads(p.read_text()) for p in sorted(cache.glob("preflight_c*.json"))}
    TC, LOGS = {}, {}
    m = statistics.mean
    for k in ("uni", "dyn", "anchor"):
        p = cache / f"{k}.log"
        if not p.exists():
            continue
        L = LOGS[k] = [json.loads(l) for l in open(p)]
        S = json.loads((cache / f"{k}.summary.json").read_text()) if (cache / f"{k}.summary.json").exists() else {}
        n = len(L)
        gm = sum(r["t_step_s"] for r in L) / 60
        tot = lambda f: sum(r[f] for r in L)  # noqa: E731
        TC[k] = {"steps": n, "stopped_early": S.get("stopped_early"), "gen_chunk": S.get("config", {}).get("gen_chunk"),
                 "train_gpu_min": round(gm, 2), "load_s": S.get("load_s"), "s_per_step": round(m(r["t_step_s"] for r in L), 2),
                 "t_rollout_ref_train_s_mean": [round(m(r[f] for r in L), 2) for f in ("t_rollout_s", "t_ref_s", "t_train_s")],
                 "rollouts_generated": tot("drawn_groups") * 8, "rollouts_trained": tot("groups") * 8, "tokens_processed": S.get("tokens_processed"),
                 "completion_tokens_trained": tot("completion_tokens"), "peak_reserved_gb": max(r["gpu_max_reserved_gb"] or 0 for r in L),
                 "drawn_group_types": {t: tot(f"drawn_{t}") for t in ("all_correct", "all_wrong", "mixed")},
                 "drawn_group_types_by_label": {lab: {t: tot(f"drawn_{lab}_{t}") for t in ("all_correct", "all_wrong", "mixed")} for lab in ("tool", "no_call")},
                 "pre_anchor_group_types": {t: tot(f"pre_anchor_{t}") for t in ("all_correct", "all_wrong", "mixed")},
                 "trained_group_types": {t: tot(f"train_{t}") for t in ("all_correct", "all_wrong", "mixed")},
                 "trained_group_types_by_label": {lab: {t: tot(f"train_{lab}_{t}") for t in ("all_correct", "all_wrong", "mixed")} for lab in ("tool", "no_call")},
                 "mixed_ratio_drawn": round(tot("drawn_mixed") / tot("drawn_groups"), 4), "mixed_ratio_trained": round(tot("train_mixed") / tot("groups"), 4),
                 "anchored_groups": tot("anchored_groups"), "nonzero_adv_total": tot("nonzero_adv"),
                 "nonzero_adv_per_step": round(tot("nonzero_adv") / n, 2),
                 "mixed_trained_per_gpu_min": round(tot("train_mixed") / gm, 3), "mixed_drawn_per_gpu_min": round(tot("drawn_mixed") / gm, 3),
                 "nonzero_adv_per_gpu_min": round(tot("nonzero_adv") / gm, 2),
                 "within_group_reward_var_mean": round(m(r["within_group_reward_var"] for r in L), 4),
                 "reward_mean_first10_last10": [round(m(r["reward_mean"] for r in L[:10]), 3), round(m(r["reward_mean"] for r in L[-10:]), 3)],
                 "reward_tool_first10_last10": [round(m(r["reward_tool_prompts"] for r in L[:10] if r["reward_tool_prompts"] is not None), 3),
                                                round(m(r["reward_tool_prompts"] for r in L[-10:] if r["reward_tool_prompts"] is not None), 3)],
                 "reward_nocall_first10_last10": [round(m(r["reward_nocall_prompts"] for r in L[:10] if r["reward_nocall_prompts"] is not None), 3),
                                                  round(m(r["reward_nocall_prompts"] for r in L[-10:] if r["reward_nocall_prompts"] is not None), 3)],
                 "tool_prompt_nocall_rate_first10_last10": [round(m(r["tool_prompt_nocall_rate"] for r in L[:10] if r["tool_prompt_nocall_rate"] is not None), 3),
                                                            round(m(r["tool_prompt_nocall_rate"] for r in L[-10:] if r["tool_prompt_nocall_rate"] is not None), 3)],
                 "kl_last10": round(m(r["kl_per_token"] for r in L[-10:]), 5), "entropy_first10_last10": [round(m(r["entropy_est"] for r in L[:10]), 4), round(m(r["entropy_est"] for r in L[-10:]), 4)],
                 "grad_norm_mean": round(m(r["grad_norm"] for r in L), 4), "clip_frac_mean": round(m(r["clip_frac"] for r in L), 4),
                 "valid_rate_min": min(r["valid_rate"] for r in L), "outcomes_total": {o: sum(r["outcomes"][o] for r in L) for o in L[0]["outcomes"]}}
    OUT["training"] = TC
    if "uni" in TC:
        for k in ("dyn", "anchor"):
            if k in TC:
                G[f"G4_{k}"] = {"mixed_ratio_trained": TC[k]["mixed_ratio_trained"], "vs_uni": TC["uni"]["mixed_ratio_trained"],
                                "pass": TC[k]["mixed_ratio_trained"] > TC["uni"]["mixed_ratio_trained"],
                                "note": "anchoring makes all-wrong groups mixed by construction (label injection)" if k == "anchor" else
                                        "dynamic sampling selects mixed groups by construction; costs 2x rollouts"}
    OUT["gates"] = G
    gpu_csv = {}
    for k in ("uni", "dyn", "anchor"):
        p = D / f"pt_n4g_grpo_{k}.gpu.csv"
        if p.exists():
            rows = [[x.strip() for x in l.split(",")] for l in p.read_text().splitlines() if l.strip()]   # time, MiB, %, W, C
            try:
                mem = [float(r[1].split()[0]) for r in rows]
                util = [float(r[2].split()[0]) for r in rows]
                temp = [float(r[4]) for r in rows]
                busy = [u for u in util if u > 0]
                gpu_csv[k] = {"samples_1hz": len(rows), "util_mean": round(m(util), 1), "util_mean_nonidle": round(m(busy), 1) if busy else 0,
                              "mem_max_mib": max(mem), "temp_max_c": max(temp), "power_max_w": max(float(r[3].split()[0]) for r in rows)}
            except (ValueError, IndexError):
                gpu_csv[k] = {"header": p.read_text().splitlines()[0]}
    OUT["gpu_monitor"] = gpu_csv
    (ROOT / "results/PT_N4G_comparison.json").write_text(json.dumps(OUT, indent=1) + "\n")
    # ------------------------------------------------------------------ figures
    FIG = ROOT / "reports/figures"
    sel_names = [n for n in (START, *GRPO) if n in res]
    plot([{"label": n, "x": [5, 10, 20, 50, 100], "y": [res[n][f"K{K}"]["correct_tool_accuracy"] for K in (5, 10, 20, 50, 100)], "mode": "both"} for n in sel_names],
         FIG / "pt_n4g_tool_acc_vs_k.svg", "N2 eval, tool items: correct-tool accuracy vs K (GRPO arms vs their S-HN start)", "K (log scale)",
         "correct-tool accuracy", xlog=True, ylim=(0.3, 1.0))
    plot([{"label": n, "x": [5, 10, 20, 50, 100], "y": [res[n][f"K{K}"]["no_call_accuracy"] for K in (5, 10, 20, 50, 100)], "mode": "both"} for n in sel_names],
         FIG / "pt_n4g_nocall_acc_vs_k.svg", "N2 eval, NO_CALL items: NO_CALL accuracy vs K (GRPO arms vs their S-HN start)", "K (log scale)",
         "NO_CALL accuracy", xlog=True, ylim=(0.0, 1.0))
    if LOGS:
        def roll(v, w=5):
            return [round(m(v[max(0, j - w + 1):j + 1]), 4) for j in range(len(v))]
        plot([{"label": f"{k} mixed groups (trained, of 8)", "x": [r["step"] for r in L], "y": roll([r["train_mixed"] for r in L]), "mode": "line"} for k, L in LOGS.items()] +
             [{"label": f"{k} mixed groups (drawn)", "x": [r["step"] for r in L], "y": roll([r["drawn_mixed"] for r in L]), "mode": "line"} for k, L in LOGS.items() if k == "dyn"],
             FIG / "pt_n4g_signal.svg", "GRPO learning signal per step (5-step rolling mean)", "optimizer step", "mixed-reward groups", ylim=(0, 16))
        plot([{"label": f"{k} tool prompts", "x": [r["step"] for r in L], "y": roll([r["reward_tool_prompts"] or 0 for r in L]), "mode": "line"} for k, L in LOGS.items()] +
             [{"label": f"{k} NO_CALL prompts", "x": [r["step"] for r in L], "y": roll([r["reward_nocall_prompts"] or 0 for r in L]), "mode": "line"} for k, L in LOGS.items()],
             FIG / "pt_n4g_reward.svg", "GRPO training reward by prompt label (5-step rolling mean)", "optimizer step", "mean reward", ylim=(0, 1))
        # dev joint accuracy vs cumulative GPU minutes of GRPO (start = 0)
        S = []
        for k, pre in (("uni", "uni"), ("dyn", "dyn"), ("anchor", "anc")):
            if k not in LOGS:
                continue
            L = LOGS[k]
            cum = np.cumsum([r["t_step_s"] for r in L]) / 60
            last = L[-1]["step"]
            pts = [(0.0, OUT["dev_joint"].get("n4grpo", {}).get("joint"))]
            for s_, tag in ((25, "025"), (50, "050"), (last, "last")):
                if s_ <= last and f"{pre}{tag}" in OUT["dev_joint"]:
                    pts.append((float(cum[s_ - 1]), OUT["dev_joint"][f"{pre}{tag}"]["joint"]))
            pts = sorted(set(p for p in pts if p[1] is not None))
            S.append({"label": f"G-{k} (dev joint)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "mode": "both"})
        plot(S, FIG / "pt_n4g_dev_vs_gpu_time.svg", "Dev joint accuracy vs GRPO GPU-minutes (from the S-HN start)", "GRPO GPU-minutes (train steps)",
             "dev joint accuracy", ylim=(0.5, 0.9))
    print(json.dumps({"n2_eval": {k: {x: v["all"][x] for x in ("joint_accuracy", "correct_tool_accuracy", "no_call_accuracy")} for k, v in res.items()},
                      "gates": G}, indent=1)[:5000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
