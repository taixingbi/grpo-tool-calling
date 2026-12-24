"""P4E-D selection (D-052, dev only): GRPO from s20w, saved steps 10/20/30 plus step 0 (s20w, window 2).
Rule: highest dev task success; ties -> earlier step. Also reports dev metrics, target families, general-suite accuracy
(GSM8K/IFEval/NQ, tools_gsm call rate) for drift monitoring, and paired dev comparisons vs step 0.
Writes results/p4e_runs/w3/selection.json"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p2_evaluate import mcnemar_exact  # noqa: E402
from scripts.p3_general_suite import OUT as GEN, score_row  # noqa: E402

W2, W3 = ROOT / "results/p4e_runs/w2", ROOT / "results/p4e_runs/w3"
STEPS = {"s20w": 0, "gs010": 10, "gs020": 20, "gs030": 30}
PY = [str(ROOT / ".venv/bin/python"), "-I"]


def main():
    tmp = W3 / "_eval"
    tmp.mkdir(exist_ok=True)
    src = {m: (W2 if m == "s20w" else W3) for m in STEPS}
    runs = {m: src[m] / f"{m}_dev.jsonl" for m in STEPS}
    out = tmp / "dev_eval.json"
    subprocess.run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl", "--runs",
                         *[f"{k}={v}" for k, v in runs.items()], "--out", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    env = json.loads(out.read_text())["models"]
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    suites = sorted({r["suite"] for r in prompts.values()})
    gen = {m: {i: score_row(prompts[i], r["completion"]) for i, r in ((r["id"], r) for r in map(json.loads, open(src[m] / f"{m}_general.jsonl")))}
           for m in STEPS}
    res = {"rule": "D-052: max dev task success over steps {0,10,20,30}; ties -> earlier step", "models": {}}
    for m, st in STEPS.items():
        d, fam = env[m]["dev"], env[m]["by_family"]
        row = {"step": st, "dev_success": d["task_success"]["rate"],
               **{k: d[k]["rate"] for k in ("unnecessary_tool_call_rate", "incorrect_refusal_rate", "semantic_argument_accuracy",
                                            "optional_filter_hallucination_rate", "multi_step_completion", "failure_recovery_rate")},
               "max_turn_terminations": d["failure_reasons"].get("limit:max_turns", 0),
               "target_families": {f: f"{fam[f]['k']}/{fam[f]['n']}" for f in fam if f[:2] in ("C1", "C2", "G1", "G6")},
               "by_category": {c: v["rate"] for c, v in env[m]["by_category"].items()},
               "general": {s: round(sum(gen[m][i]["correct"] for i in prompts if prompts[i]["suite"] == s) /
                                    sum(1 for i in prompts if prompts[i]["suite"] == s), 4) for s in suites},
               "tools_gsm_tool_call_rate": round(sum(gen[m][i]["tool_call"] for i in prompts if prompts[i]["suite"] == "tools_gsm") /
                                                 sum(1 for i in prompts if prompts[i]["suite"] == "tools_gsm"), 4)}
        if st:
            o = tmp / f"cmp_s20w_{m}.json"
            subprocess.run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl", "--runs", f"s20w={runs['s20w']}",
                                 f"{m}={runs[m]}", "--compare", "s20w", m, "--out", str(o)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            c = json.loads(o.read_text())["comparison"]["dev"]
            row["vs_step0_dev"] = {k: c[k] for k in ("delta_pp", "cluster_ci95_pp", "mcnemar_p")}
            gsm = [i for i in prompts if prompts[i]["suite"] == "gsm8k"]
            fx = sum(not gen["s20w"][i]["correct"] and gen[m][i]["correct"] for i in gsm)
            br = sum(gen["s20w"][i]["correct"] and not gen[m][i]["correct"] for i in gsm)
            row["gsm8k_vs_step0"] = {"delta_pp": round(100 * (fx - br) / len(gsm), 2), "fixed": fx, "broken": br, "p": mcnemar_exact(fx, br)}
        res["models"][m] = row
    res["selected"] = max(STEPS, key=lambda m: (res["models"][m]["dev_success"], -STEPS[m]))
    (W3 / "selection.json").write_text(json.dumps(res, indent=2) + "\n")
    for m, r in res["models"].items():
        print(m, {k: v for k, v in r.items() if k not in ("by_category",)})
    print("selected:", res["selected"])


if __name__ == "__main__":
    main()
