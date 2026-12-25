"""Paper 1 / PT-R (D-078): dev learning curves joined with compute, and the replication figures (CPU, SVG, no deps).

  python paper1-post-training/eval/pt_r_figures.py   -> results/pt_runs/r1/dev_curves.json, reports/figures/pt_r_*.svg
Dev curves use the dev split (selection data) for every checkpoint of every run; nothing here selects anything.
Confirm / test numbers come from analysis_replication.json (written after the freezes).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import evalx as X  # noqa: E402
from routing.svgplot import plot  # noqa: E402

R = ROOT / "results/pt_runs"
FIG = ROOT / "reports/figures"
DEV = {e["id"]: e for e in map(json.loads, open(ROOT / "data/processed/pt/dev.jsonl"))}
PRIMARY = ("seen_tool", "unseen_tool", "nocall", "family")


def devm(p):
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p)]
    ids = [r["id"] for r in rows if DEV[r["id"]]["track"] in PRIMARY]
    by = {r["id"]: r for r in rows}
    outs = [X.outcome_x(by[i]["pred"], DEV[i]) for i in ids]
    s = X.summarize(outs, [DEV[i]["label"] for i in ids])
    u = [X.correct(X.outcome_x(by[i]["pred"], DEV[i])) for i in by if DEV[i]["track"] == "unseen_tool"]
    return {"joint": s["joint_accuracy"], "no_call": s["no_call_accuracy"], "tool": s["correct_tool_accuracy"],
            "unseen": round(sum(u) / len(u), 4), "all_items_joint": round(sum(X.correct(X.outcome_x(r["pred"], DEV[r["id"]])) for r in rows) / len(rows), 4)}


RUNS = {  # run -> (compute key, [(step, dev file)])
    "SFT s42": ("sft:sft_s42", [(s, R / f"w1/sft_dev.sft{s}.R_name.dev.jsonl") for s in (125, 250, 375, 500)]),
    "SFT s43": ("sft:sft_s43", [(s, R / f"r1/sftR_dev.s43_{s}.R_name.dev.jsonl") for s in (125, 250, 375, 500)]),
    "SFT s44": ("sft:sft_s44", [(s, R / f"r1/sftR_dev.s44_{s}.R_name.dev.jsonl") for s in (125, 250, 375, 500)]),
    "SFT-P1200 (GRPO prompts 1-150)": ("sft:sftP1200", [(75, R / "r1/grpoR_dev.sP1200.R_name.dev.jsonl")]),
    "SFT-P2400 (GRPO prompts 1-300)": ("sft:sftP2400", [(150, R / "r1/grpoR_dev.sP2400.R_name.dev.jsonl")]),
    "GRPO s42": ("grpo:grpoC_s42", [(s, R / f"w1/grpoC_dev.gC{s:03d}.R_name.dev.jsonl") for s in (50, 100, 150)] +
                 [(s, R / f"w1/grpoCx_dev.gC{s}.R_name.dev.jsonl") for s in (200, 250, 300)] +
                 [(s, R / f"r2/extR_dev.qC{s}.R_name.dev.jsonl") for s in (350, 400, 450, 500)]),
    "GRPO s43": ("grpo:grpoC_s43", [(s, R / f"r1/grpoR_dev.g43_{s:03d}.R_name.dev.jsonl") for s in (50, 100, 150)]),
    "GRPO s44": ("grpo:grpoC_s44", [(s, R / f"r1/grpoR_dev.g44_{s:03d}.R_name.dev.jsonl") for s in (50, 100, 150)]),
    "Granite SFT": ("sft:granite_sft", [(s, R / f"r2/g_dev.gs{s}.R_name.dev.jsonl") for s in (125, 250, 375, 500)]),
    "Granite GRPO": ("grpo:granite_grpo", [(s, R / f"r2/g_dev.gg{s:03d}.R_name.dev.jsonl") for s in (50, 100, 150)]),
}


def main() -> int:
    comp = json.loads((R / "r1/training_compute.json").read_text())
    base = {"Qwen base": devm(R / "w1/base_dev.base.R_name.dev.jsonl"), "Granite base": devm(R / "r2/gbase_dev.gserve.R_name.dev.jsonl")}
    curves = {}
    for run, (ck, pts) in RUNS.items():
        kind, key = ck.split(":")
        c = comp[kind].get(key, {})
        # GRPO s42 steps 301-500 live in the grpoCx run; offset its GPU time by the s42 300-step total
        rows = []
        for step, p in pts:
            m = devm(p)
            if m is None:
                continue
            cc = c.get("checkpoints", {}).get(str(step))
            if run == "GRPO s42" and step > 300:
                cx = comp["grpo"].get("grpoCx_s42", {}).get("checkpoints", {}).get(str(step))
                c300 = c["checkpoints"]["300"]
                cc = {"gpu_s": c300["gpu_s"] + cx["gpu_s"], "tokens_approx": c300["tokens_approx"] + cx["tokens_approx"]} if cx else None
            rows.append({"step": step, **m, "gpu_h": round(cc["gpu_s"] / 3600, 4) if cc else None,
                         "tokens_m": round((cc.get("tokens") or cc.get("tokens_approx")) / 1e6, 3) if cc else None})
        if rows:
            curves[run] = rows
    (R / "r1/dev_curves.json").write_text(json.dumps({"base": base, "curves": curves}, indent=1) + "\n")
    FIG.mkdir(parents=True, exist_ok=True)
    qwen = [k for k in curves if not k.startswith("Granite")]
    for xkey, xl, fn in (("gpu_h", "training GPU hours (RTX 3090; GRPO includes rollout generation)", "pt_r_dev_acc_vs_gpu_hours.svg"),
                         ("step", "optimizer steps", "pt_r_dev_acc_vs_steps.svg"),
                         ("tokens_m", "training tokens processed (millions; GRPO approximate)", "pt_r_dev_acc_vs_tokens.svg")):
        S = [{"label": k, "x": [r[xkey] for r in curves[k] if r[xkey] is not None], "y": [r["joint"] for r in curves[k] if r[xkey] is not None],
              "mode": "both", "dash": "s4" in k and "GRPO" in k} for k in qwen]
        S.append({"label": "frozen base", "x": [0], "y": [base["Qwen base"]["joint"]], "mode": "scatter", "color": "#111"})
        plot(S, FIG / fn, "Qwen2.5-1.5B dev joint accuracy (primary composite) vs training budget", xl, "dev joint accuracy", ylim=(0.8, 1.0))
    for met, lab in (("no_call", "NO_CALL accuracy"), ("tool", "correct-tool accuracy"), ("unseen", "unseen-tool accuracy")):
        S = [{"label": k, "x": [r["gpu_h"] for r in curves[k] if r["gpu_h"] is not None], "y": [r[met] for r in curves[k] if r["gpu_h"] is not None],
              "mode": "both"} for k in qwen]
        plot(S, FIG / f"pt_r_dev_{met}_vs_gpu_hours.svg", f"Qwen2.5-1.5B dev {lab} vs training GPU hours", "training GPU hours", lab, ylim=(0.6, 1.0))
    S = [{"label": k, "x": [r["step"] for r in curves[k]], "y": [r["joint"] for r in curves[k]], "mode": "both"} for k in curves if "GRPO" in k]
    plot(S, FIG / "pt_r_grpo_learning_curve.svg", "GRPO from base: dev joint accuracy by optimizer step", "GRPO optimizer step", "dev joint accuracy", ylim=(0.75, 1.0))
    rs = json.loads((R / "r1/reward_signal.json").read_text()) if (R / "r1/reward_signal.json").exists() else None
    if rs:
        S = []
        for k, v in rs["logs"].items():
            xs = [int(w["steps"].split("-")[0]) for w in v["windows"]]
            S.append({"label": k, "x": xs, "y": [w["zero_var_frac"] for w in v["windows"]], "mode": "line"})
        plot(S, FIG / "pt_r_zero_variance_groups.svg", "Share of zero-variance GRPO groups during training (10-step means)", "GRPO step",
             "zero-variance groups / all groups", ylim=(0.0, 1.0))
    ap = R / "r1/analysis_replication.json"
    if ap.exists():
        A = json.loads(ap.read_text())
        S = []
        arms = ["A_base", "B_sft", "C_grpo", "B_sft500", "C_grpo100", "P1200_sft_exposure", "D_sft_grpo", "D2_filtered", "Cx_selected", "ref_7b"]
        for split, col in (("confirm", "#1f77b4"), ("test", "#ff7f0e")):
            ag = A["splits"][split]["aggregate"]
            xs, ys, tx = [], [], []
            for j, arm in enumerate(arms):
                if arm in ag:
                    for v in ag[arm]["per_seed"]:
                        xs.append(j + (0.1 if split == "test" else -0.1))
                        ys.append(v)
                        tx.append("")
            S.append({"label": f"{split}: each seed", "x": xs, "y": ys, "mode": "scatter", "color": col})
            S.append({"label": f"{split}: seed mean", "x": [j + (0.1 if split == "test" else -0.1) for j, a_ in enumerate(arms) if a_ in ag],
                      "y": [ag[a_]["mean"] for a_ in arms if a_ in ag], "mode": "scatter", "color": "#111",
                      "text": [a_.replace("_", " ") if split == "confirm" else "" for a_ in arms if a_ in ag]})
        plot(S, FIG / "pt_r_sft_vs_grpo_seeds.svg", "Joint accuracy by arm and seed (x: " + ", ".join(f"{j}={a_}" for j, a_ in enumerate(arms)) + ")",
             "arm index", "joint accuracy (primary composite)", xlim=(-0.5, len(arms) - 0.5), ylim=(0.8, 1.0))
        S = []
        for arm in ("B_sft", "C_grpo", "B_sft500", "C_grpo100"):
            for split, dash in (("confirm", False), ("test", True)):
                ag = A["splits"][split]["aggregate"].get(arm)
                if ag:
                    S.append({"label": f"{arm} ({split})", "x": ag["seeds"], "y": ag["per_seed"], "mode": "both", "dash": dash})
        plot(S, FIG / "pt_r_seed_variability.svg", "Seed variability: joint accuracy per training seed (same evaluation items)", "training seed",
             "joint accuracy", xlim=(41.5, 44.5), ylim=(0.85, 1.0))
        S = []
        fam = [("Qwen", ("A_base", "B_sft", "C_grpo", "D_sft_grpo")), ("Granite", ("M0_granite", "M1_granite_sft", "M2_granite_grpo", "M3_granite_sft_grpo"))]
        ag = A["splits"]["confirm"]["aggregate"]
        for name, arms_ in fam:
            S.append({"label": name, "x": [j for j, a_ in enumerate(arms_) if a_ in ag], "y": [ag[a_]["mean"] for a_ in arms_ if a_ in ag], "mode": "both"})
        plot(S, FIG / "pt_r_cross_family.svg", "Confirm joint accuracy by method and model family (0 base, 1 SFT, 2 GRPO, 3 SFT->GRPO)",
             "method", "joint accuracy (confirm primary)", xlim=(-0.3, 3.3), ylim=(0.6, 1.0))
        S = []
        mets = [("seen_mean", "seen"), ("unseen_mean", "unseen"), ("unseen_excl_alias_mean", "unseen excl. alias"), ("unseen_novel_mean", "unseen novel"),
                ("family_mean", "family"), ("hard_mean", "hard")]
        for arm in ("A_base", "B_sft", "C_grpo", "ref_7b", "M0_granite", "M1_granite_sft", "M2_granite_grpo"):
            if arm in ag:
                S.append({"label": arm, "x": list(range(len(mets))), "y": [ag[arm][m] for m, _ in mets], "mode": "both"})
        plot(S, FIG / "pt_r_generalization.svg", "Confirm accuracy by track (0 seen, 1 unseen, 2 unseen excl. alias, 3 unseen novel, 4 family, 5 hard)",
             "track", "accuracy", xlim=(-0.3, 5.3), ylim=(0.4, 1.0))
    print("figures written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
