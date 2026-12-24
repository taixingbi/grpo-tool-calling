"""P4F-C selection (D-058, dev only): corrective-SFT candidates t1, t2, t3, t3s43 vs references s20w and e2.
Sources: candidates and the plain-format / executed-GSM dev runs of the references from P4-F window 1; the references'
env-format dev, general suite, BFCL single-turn dev and BFCL multi-turn (even scenarios) from P4-E window 4 (same
harness, same prompts). Writes results/p4f_runs/w1/selection.json"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p2_evaluate import mcnemar_exact, official  # noqa: E402
from scripts.p3_general_suite import OUT as GEN, score_row  # noqa: E402
from scripts.p4f_metrics import bfcl_mt, env_termination, gsm_tools, load, rate  # noqa: E402

W1, W4 = ROOT / "results/p4f_runs/w1", ROOT / "results/p4e_runs/w4"
PY, BFCL = [str(ROOT / ".venv/bin/python"), "-I"], [str(ROOT / ".venv-bfcl/bin/python"), "-I"]
CANDS = ["t1", "t2", "t3", "t3s43"]
REFS = ["e2", "s20w"]
ROWS_ORDER = {"t1": 747, "t2": 747, "t3": 1032, "t3s43": 1032}
MT_DEV = ROOT / "data/processed/p4f/bfcl_mt_dev_entries.jsonl"
TASKS = ROOT / "data/processed/p3/tasks_full.jsonl"
GSM = ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl"


def src(m, kind):
    ref = m in REFS
    return {"dev": (W4 if ref else W1) / f"{m}_dev.jsonl", "devplain": W1 / f"{m}_devplain.jsonl", "gsmdev": W1 / f"{m}_gsmdev.jsonl",
            "general": (W4 if ref else W1) / f"{m}_general.jsonl",
            "bfclst": (W4 / f"p4e_w4_bfclst_{m}.jsonl") if ref else (W1 / f"p4f_w1_bfclst_{m}.jsonl"),
            "mt": (W4 / f"{m}_bfcl_mt.jsonl") if ref else (W1 / f"{m}_bfcl_mt_dev.jsonl")}[kind]


def p3eval(runs: dict, out: Path, compare=None):
    cmd = PY + ["scripts/p3_evaluate.py", "--tasks", str(TASKS), "--runs", *[f"{k}={v}" for k, v in runs.items()], "--out", str(out)]
    if compare:
        cmd += ["--compare", *compare]
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def main() -> int:
    tmp = W1 / "_eval"
    tmp.mkdir(exist_ok=True)
    models = REFS + CANDS
    T = {t["task_id"]: t for t in map(json.loads, open(TASKS))}
    G = {t["task_id"]: t for t in map(json.loads, open(GSM))}
    env = {fmt: p3eval({m: src(m, fmt) for m in models}, tmp / f"dev_{fmt}.json")["models"] for fmt in ("dev", "devplain")}
    pairs = {m: p3eval({"s20w": src("s20w", "dev"), m: src(m, "dev")}, tmp / f"cmp_s20w_{m}.json", ["s20w", m])["comparison"]["dev"]
             for m in CANDS}
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    gen = {m: {r["id"]: score_row(prompts[r["id"]], r["completion"]) for r in load(src(m, "general"))} for m in models}
    st = {m: {i: bool(r["valid"]) for i, r in official(src(m, "bfclst")).items()} for m in models}
    ent_ids = {json.loads(l)["id"] for l in open(MT_DEV)}
    mt = {}
    for m in models:
        ro = [r for r in load(src(m, "mt")) if r["id"] in ent_ids]
        dst = src(m, "mt").with_suffix(".scored.jsonl") if m in CANDS else W4 / f"{m}_bfcl_mt.scored.jsonl"
        if not dst.exists():
            subprocess.run(BFCL + ["scripts/bfcl_mt/score.py", "score", str(MT_DEV), str(src(m, "mt")), str(dst)], check=True, cwd=ROOT,
                           stdout=subprocess.DEVNULL)
        mt[m] = bfcl_mt(ro, {r["id"]: r for r in load(dst)})
    res = {"rule": "D-058", "models": {}}
    for m in models:
        d, dp = env["dev"][m]["dev"], env["devplain"][m]["dev"]
        un = rate(d["unnecessary_tool_call_rate"]["k"] + dp["unnecessary_tool_call_rate"]["k"],
                  d["unnecessary_tool_call_rate"]["n"] + dp["unnecessary_tool_call_rate"]["n"])
        row = {"dev_success_env": d["task_success"]["rate"], "dev_success_plain": dp["task_success"]["rate"],
               "mean_dev_success": round((d["task_success"]["rate"] + dp["task_success"]["rate"]) / 2, 4),
               "unnecessary_tool_call_pooled": un,
               **{f"{k}_{f}": blk[k]["rate"] for f, blk in (("env", d), ("plain", dp))
                  for k in ("multi_step_completion", "failure_recovery_rate", "semantic_argument_accuracy", "incorrect_refusal_rate",
                            "optional_filter_hallucination_rate", "unnecessary_tool_call_rate")},
               "invocation_env": {k: d["invocation"][k] for k in ("precision", "recall")},
               "invocation_plain": {k: dp["invocation"][k] for k in ("precision", "recall")},
               "termination_env": env_termination(load(src(m, "dev")), T),
               "termination_plain": env_termination(load(src(m, "devplain")), T),
               "gsm_tools_dev": gsm_tools(load(src(m, "gsmdev")), G),
               "bfcl_st_dev": round(sum(st[m].values()) / len(st[m]), 4), "bfcl_mt_dev": mt[m],
               "general": {s: round(sum(gen[m][i]["correct"] for i in gen[m] if prompts[i]["suite"] == s) /
                                    sum(1 for i in gen[m] if prompts[i]["suite"] == s), 4) for s in ("gsm8k", "ifeval", "nq_open", "tools_gsm", "tools_nq")},
               "target_families_env": {f: f"{v['k']}/{v['n']}" for f, v in env["dev"][m]["by_family"].items() if f[:2] in ("C1", "C2", "G1", "G6")}}
        res["models"][m] = row
    s, e = res["models"]["s20w"], res["models"]["e2"]
    for m in CANDS:
        r = res["models"][m]
        gm = {}
        for suite, th, pth in (("gsm8k", -3.0, 0.05), ("ifeval", -5.0, None), ("nq_open", -5.0, None)):
            ids = [i for i in gen[m] if prompts[i]["suite"] == suite]
            fx = sum(not gen["s20w"][i]["correct"] and gen[m][i]["correct"] for i in ids)
            br = sum(gen["s20w"][i]["correct"] and not gen[m][i]["correct"] for i in ids)
            dpp, p = 100 * (fx - br) / len(ids), mcnemar_exact(fx, br)
            gm[suite] = {"delta_pp": round(dpp, 2), "p": p, "material": dpp <= th and (pth is None or p < pth)}
        r["general_vs_s20w"] = gm
        r["vs_s20w_dev_env"] = {k: pairs[m][k] for k in ("delta_pp", "cluster_ci95_pp", "mcnemar_p")}
        r["gates"] = {
            "1_success_within_3pp_of_s20w": r["dev_success_env"] >= s["dev_success_env"] - 0.03,
            "2_multistep_within_5pp": r["multi_step_completion_env"] >= s["multi_step_completion_env"] - 0.05,
            "3_recovery_within_5pp": r["failure_recovery_rate_env"] >= s["failure_recovery_rate_env"] - 0.05,
            "4_unnecessary_le_15pct": r["unnecessary_tool_call_pooled"]["rate"] <= 0.15,
            "5_mt_force_term_le_half_s20w": r["bfcl_mt_dev"]["force_termination"]["rate"] <= 0.5 * s["bfcl_mt_dev"]["force_termination"]["rate"],
            "6_mt_within_2pp_of_e2": r["bfcl_mt_dev"]["accuracy"]["rate"] >= e["bfcl_mt_dev"]["accuracy"]["rate"] - 0.02,
            "7_bfcl_st_within_3pp_of_e2": r["bfcl_st_dev"] >= e["bfcl_st_dev"] - 0.03,
            "8_gsm_tools_ge_80pct_e2": r["gsm_tools_dev"]["accuracy"]["rate"] >= 0.8 * e["gsm_tools_dev"]["accuracy"]["rate"],
            "9_no_material_general_regression": not any(v["material"] for v in gm.values())}
        r["n_gates_passed"] = sum(r["gates"].values())
        r["passes"] = all(r["gates"].values())
    ok = [m for m in CANDS if res["models"][m]["passes"]]
    if ok:
        res["selected"] = max(ok, key=lambda m: (res["models"][m]["mean_dev_success"], -ROWS_ORDER[m]))
        res["selected_status"] = "passes all gates"
    else:
        res["selected"] = max(CANDS, key=lambda m: (res["models"][m]["n_gates_passed"], res["models"][m]["mean_dev_success"], -ROWS_ORDER[m]))
        res["selected_status"] = "best failing (no candidate passes every gate)"
    (W1 / "selection.json").write_text(json.dumps(res, indent=2) + "\n")
    for m in models:
        r = res["models"][m]
        print(m, {k: r[k] for k in ("dev_success_env", "dev_success_plain", "multi_step_completion_env", "failure_recovery_rate_env", "bfcl_st_dev")},
              "unnec", r["unnecessary_tool_call_pooled"]["rate"], "mt", r["bfcl_mt_dev"]["accuracy"]["rate"], "fq", r["bfcl_mt_dev"]["force_termination"]["rate"],
              "gsmT", r["gsm_tools_dev"]["accuracy"]["rate"], r["general"], r["target_families_env"])
        if "gates" in r:
            print("   gates", [k.split("_")[0] for k, v in r["gates"].items() if not v], "failed;", r["vs_s20w_dev_env"], r["general_vs_s20w"])
    print("selected:", res["selected"], res["selected_status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
