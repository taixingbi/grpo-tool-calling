"""P4E-B selection (D-052, dev only): balanced-SFT mixtures vs E2 / original E (Phase 4 window-6 references).
Gates: unnecessary-call rate on no-tool dev tasks <= 40%; BFCL single-turn dev >= E2 - 3 pp; no GSM8K material
regression vs E2 (-3 pp with McNemar p < 0.05). Winner: highest dev success among passing; ties -> lower share.
Writes results/p4e_runs/w1/selection.json (round 1) or results/p4e_runs/w2/selection.json (--round 2: s20r, s20w gated;
s20 and fallback-GRPO checkpoints ge010/ge015 reported, env metrics only for ge*)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p2_evaluate import mcnemar_exact, official  # noqa: E402
from scripts.p3_general_suite import OUT as GEN, score_row  # noqa: E402

W1, W2, W6 = ROOT / "results/p4e_runs/w1", ROOT / "results/p4e_runs/w2", ROOT / "results/p4_runs/w6"
MODELS = {"e2": None, "e": None, "s10": 10, "s20": 20, "s30": 30}
OUTDIR = W1
SRC = {}  # model -> run dir for its window outputs
CAND = ("s10", "s20", "s30")
ENV_ONLY = ()


def dev_only(src, dst):
    with open(dst, "w") as f:
        for l in open(src):
            if ".dev." in json.loads(l)["task_id"]:
                f.write(l)
    return dst


def main():
    global MODELS, OUTDIR, CAND, ENV_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.round == 2:
        MODELS = {"e2": None, "e": None, "s20": None, "s20r": 20, "s20w": 20}
        OUTDIR, CAND, ENV_ONLY = W2, ("s20r", "s20w"), ("ge010", "ge015")
    for m in MODELS:
        SRC[m] = W2 if m in ("s20r", "s20w") else W1
    tmp = OUTDIR / "_eval"
    tmp.mkdir(exist_ok=True)
    TMP = tmp
    runs = {"e2": dev_only(W6 / "e2_env.jsonl", TMP / "e2_dev.jsonl"), "e": dev_only(W6 / "e_env.jsonl", TMP / "e_dev.jsonl"),
            **{m: SRC[m] / f"{m}_dev.jsonl" for m in MODELS if m not in ("e2", "e")},
            **{m: W2 / f"{m}_dev.jsonl" for m in ENV_ONLY}}
    out = TMP / "dev_eval.json"
    subprocess.run([str(ROOT / ".venv/bin/python"), "-I", "scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl",
                    "--runs", *[f"{k}={v}" for k, v in runs.items()], "--out", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    env = json.loads(out.read_text())["models"]
    pairs = {}
    for m in (*CAND, *ENV_ONLY):
        for ref in ("e2", "e"):
            o = TMP / f"cmp_{ref}_{m}.json"
            subprocess.run([str(ROOT / ".venv/bin/python"), "-I", "scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl",
                            "--runs", f"{ref}={runs[ref]}", f"{m}={runs[m]}", "--compare", ref, m, "--out", str(o)],
                           check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            pairs[f"{ref}->{m}"] = json.loads(o.read_text())["comparison"]["dev"]
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    gsm = [i for i, r in prompts.items() if r["suite"] == "gsm8k"]
    tgsm = [i for i, r in prompts.items() if r["suite"] == "tools_gsm"]
    gen = {}
    for m in MODELS:
        p = (W6 / f"{m}_general.jsonl") if m in ("e2", "e") else (SRC[m] / f"{m}_general.jsonl")
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        gen[m] = {i: score_row(prompts[i], rows[i]["completion"]) for i in gsm + tgsm}
    st = {}
    for m in MODELS:
        p = (W6 / f"p4_w6_bfclst_{m}.jsonl") if m in ("e2", "e") else (SRC[m] / f"p4e_{SRC[m].name}_bfclst_{m}.jsonl")
        st[m] = {i: bool(r["valid"]) for i, r in official(p).items()}
    res = {"references": "Phase 4 window 6 (E2, E)", "models": {}}
    for m in MODELS:
        d = env[m]["dev"]
        fam = env[m]["by_family"]
        g_acc = sum(gen[m][i]["correct"] for i in gsm) / len(gsm)
        fixed = sum(not gen["e2"][i]["correct"] and gen[m][i]["correct"] for i in gsm)
        broken = sum(gen["e2"][i]["correct"] and not gen[m][i]["correct"] for i in gsm)
        sfx, sbr = sum(not st["e2"][i] and st[m][i] for i in st[m]), sum(st["e2"][i] and not st[m][i] for i in st[m])
        row = {"dev_success": d["task_success"]["rate"], "unnecessary_tool_call_rate": d["unnecessary_tool_call_rate"]["rate"],
               "incorrect_refusal_rate": d["incorrect_refusal_rate"]["rate"], "semantic_argument_accuracy": d["semantic_argument_accuracy"]["rate"],
               "optional_filter_hallucination_rate": d["optional_filter_hallucination_rate"]["rate"],
               "multi_step_completion": d["multi_step_completion"]["rate"], "failure_recovery_rate": d["failure_recovery_rate"]["rate"],
               "max_turn_terminations": d["failure_reasons"].get("limit:max_turns", 0),
               "target_families": {f: f"{fam[f]['k']}/{fam[f]['n']}" for f in fam if f[:2] in ("C1", "C2", "G1", "G6") and ".dev" not in f},
               "by_category": {c: v["rate"] for c, v in env[m]["by_category"].items()},
               "gsm8k": round(g_acc, 4), "gsm8k_vs_e2": {"delta_pp": round(100 * (fixed - broken) / len(gsm), 2), "fixed": fixed, "broken": broken, "p": mcnemar_exact(fixed, broken)},
               "tools_gsm_tool_call_rate": round(sum(gen[m][i]["tool_call"] for i in tgsm) / len(tgsm), 4),
               "bfcl_st_dev": round(sum(st[m].values()) / len(st[m]), 4),
               "bfcl_st_vs_e2": {"delta_pp": round(100 * (sfx - sbr) / len(st[m]), 2), "fixed": sfx, "broken": sbr, "p": mcnemar_exact(sfx, sbr)}}
        if MODELS[m] is not None:
            row["gates"] = {"overcalling_le_40pct": row["unnecessary_tool_call_rate"] <= 0.40,
                            "bfcl_st_within_3pp": row["bfcl_st_vs_e2"]["delta_pp"] >= -3.0,
                            "no_gsm8k_material_regression": not (row["gsm8k_vs_e2"]["delta_pp"] <= -3.0 and row["gsm8k_vs_e2"]["p"] < 0.05)}
            row["passes"] = all(row["gates"].values())
            row["vs_e2_dev"] = pairs[f"e2->{m}"]
            row["vs_e_dev"] = pairs[f"e->{m}"]
        res["models"][m] = row
    for m in ENV_ONLY:
        d, fam = env[m]["dev"], env[m]["by_family"]
        res["models"][m] = {"dev_success": d["task_success"]["rate"], "unnecessary_tool_call_rate": d["unnecessary_tool_call_rate"]["rate"],
                            "incorrect_refusal_rate": d["incorrect_refusal_rate"]["rate"], "semantic_argument_accuracy": d["semantic_argument_accuracy"]["rate"],
                            "optional_filter_hallucination_rate": d["optional_filter_hallucination_rate"]["rate"],
                            "multi_step_completion": d["multi_step_completion"]["rate"], "failure_recovery_rate": d["failure_recovery_rate"]["rate"],
                            "max_turn_terminations": d["failure_reasons"].get("limit:max_turns", 0),
                            "target_families": {f: f"{fam[f]['k']}/{fam[f]['n']}" for f in fam if f[:2] in ("C1", "C2", "G1", "G6") and ".dev" not in f},
                            "vs_e2_dev": pairs[f"e2->{m}"], "vs_e_dev": pairs[f"e->{m}"], "env_only": True}
    ok = [m for m in CAND if res["models"][m]["passes"]]
    res["selected"] = max(ok, key=lambda m: (res["models"][m]["dev_success"], -MODELS[m])) if ok else None
    (OUTDIR / "selection.json").write_text(json.dumps(res, indent=2) + "\n")
    for m, r in res["models"].items():
        print(m, {k: r.get(k) for k in ("dev_success", "unnecessary_tool_call_rate", "incorrect_refusal_rate", "semantic_argument_accuracy",
                                    "optional_filter_hallucination_rate", "multi_step_completion", "failure_recovery_rate", "max_turn_terminations",
                                    "gsm8k", "tools_gsm_tool_call_rate", "bfcl_st_dev")}, r["target_families"], r.get("gates"))
    print("selected:", res["selected"])
    for k in (*CAND, *ENV_ONLY):
        print(k, "vs e2", {x: res["models"][k]["vs_e2_dev"][x] for x in ("delta_pp", "cluster_ci95_pp", "mcnemar_p")},
              "vs e", {x: res["models"][k]["vs_e_dev"][x] for x in ("delta_pp", "cluster_ci95_pp", "mcnemar_p")},
              "bfcl", res["models"][k].get("bfcl_st_vs_e2"), "gsm", res["models"][k].get("gsm8k_vs_e2"))


if __name__ == "__main__":
    main()
