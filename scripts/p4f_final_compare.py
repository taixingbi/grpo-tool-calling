"""Phase 4-F final comparison (CPU, after the final window) -> results/P4F_comparison.json.
  python scripts/p4f_final_compare.py --models t3 t3s43 s20w e2 gs030 d020 base --selected t3 \
      --pairs s20w:t3 e2:t3 gs030:t3 s20w:t3s43 e2:s20w
Same window for every model (P4-F w2): environment confirm set (env + plain format; p3_evaluate, template-cluster CI),
GSM8K-test with tools executed (250), BFCL multi-turn odd scenarios (400; scenario-cluster CI), BFCL single-turn
holdout (3,175), general suite (D-045 thresholds). The D-058 gates are re-evaluated on these confirmatory measures
(reported; selection was made on dev)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p2_evaluate import official  # noqa: E402
from scripts.p3_general_suite import OUT as GEN, score_row  # noqa: E402
from scripts.p4_final_compare import THRESH, paired  # noqa: E402
from scripts.p4f_metrics import bfcl_mt, env_termination, gsm_correct, gsm_tools, load, rate  # noqa: E402

PY, BFCL = [str(ROOT / ".venv/bin/python"), "-I"], [str(ROOT / ".venv-bfcl/bin/python"), "-I"]
CONF = ROOT / "data/processed/p4f/confirm_tasks.jsonl"
GSM = ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl"
MT = ROOT / "data/processed/p4f/bfcl_mt_confirm_entries.jsonl"
KEYS = ["task_success", "incorrect_refusal_rate", "semantic_argument_accuracy", "optional_filter_hallucination_rate",
        "unnecessary_tool_call_rate", "unnecessary_clarification_rate", "multi_step_completion", "failure_recovery_rate"]


def run(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/p4f_runs/w2")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--selected", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out", default="results/P4F_comparison.json")
    a = ap.parse_args()
    rd, tmp = ROOT / a.run_dir, ROOT / a.run_dir / "_eval"
    tmp.mkdir(exist_ok=True)
    pairs = [tuple(p.split(":")) for p in a.pairs]
    T = {t["task_id"]: t for t in map(json.loads, open(CONF))}
    G = {t["task_id"]: t for t in map(json.loads, open(GSM))}
    out = {"run_dir": a.run_dir, "models": a.models, "selected": a.selected, "selection": "D-058 (dev only)",
           "confirmatory": {"env": "data/processed/p4f/confirm_tasks.jsonl (exploratory: Phase 3 holdout templates, new worlds)",
                            "gsm_tools": "GSM8K test 250 (general-suite indices), executed", "bfcl_mt": "odd scenarios (400)",
                            "bfcl_st": "frozen holdout (3,175)"}, "env": {}, "pairs": {}}
    # environment confirm, both formats
    for fmt, suf in (("env", "confirm"), ("plain", "confirmplain")):
        runs = {m: rd / f"{m}_{suf}.jsonl" for m in a.models}
        o = tmp / f"env_{fmt}.json"
        run(PY + ["scripts/p3_evaluate.py", "--tasks", str(CONF), "--runs", *[f"{k}={v}" for k, v in runs.items()], "--out", str(o)])
        allm = json.loads(o.read_text())["models"]
        blk = {}
        for m in a.models:
            h = allm[m]["all_holdouts"]
            blk[m] = {k: h[k]["rate"] for k in KEYS} | {
                "unnecessary_k_n": [h["unnecessary_tool_call_rate"]["k"], h["unnecessary_tool_call_rate"]["n"]],
                "invocation": {k: h["invocation"][k] for k in ("precision", "recall")},
                "by_split": {s: allm[m][s]["task_success"]["rate"] for s in allm[m] if s.startswith("holdout")},
                "termination": env_termination(load(runs[m]), T),
                "target_families": {f: f"{v['k']}/{v['n']}" for f, v in allm[m]["by_family"].items() if f[:2] in ("C1", "C2", "G1", "G6")}}
        out["env"][fmt] = blk
        for x, y in pairs:
            o = tmp / f"cmp_{fmt}_{x}_{y}.json"
            run(PY + ["scripts/p3_evaluate.py", "--tasks", str(CONF), "--runs", f"{x}={runs[x]}", f"{y}={runs[y]}", "--compare", x, y, "--out", str(o)])
            c = json.loads(o.read_text())["comparison"]["all_holdouts"]
            out["pairs"].setdefault(f"{x}->{y}", {})[f"env_{fmt}"] = {k: c[k] for k in ("delta_pp", "cluster_ci95_pp", "mcnemar_p", "fixed", "broken")}
    # GSM8K with tools, executed
    gs = {m: load(rd / f"{m}_gsmconfirm.jsonl") for m in a.models}
    out["gsm_tools"] = {m: gsm_tools(gs[m], G) for m in a.models}
    gacc = {m: {r["task_id"]: r["termination_reason"] == "final_answer" and gsm_correct(r.get("final_answer"),
                                                                                         G[r["task_id"]]["hidden"]["checks"][0]["any_of"][0])
                for r in gs[m]} for m in a.models}
    # BFCL multi-turn (odd scenarios)
    mt, mtv = {}, {}
    for m in a.models:
        src = rd / f"{m}_bfcl_mt_confirm.jsonl"
        dst = rd / f"{m}_bfcl_mt_confirm.scored.jsonl"
        if not dst.exists():
            run(BFCL + ["scripts/bfcl_mt/score.py", "score", str(MT), str(src), str(dst)])
        sc = {r["id"]: r for r in load(dst)}
        ro = load(src)
        mt[m] = bfcl_mt(ro, sc)
        mtv[m] = {r["id"]: bool(sc[r["id"]]["valid"]) for r in ro}
    scen = {json.loads(l)["id"]: json.loads(l)["scenario"] for l in open(MT)}
    out["bfcl_mt_confirm"] = mt
    # BFCL single-turn holdout
    st = {m: {i: bool(r["valid"]) for i, r in official(rd / f"p4f_w2_bfclho_{m}.jsonl").items()} for m in a.models}
    out["bfcl_st_holdout"] = {m: rate(sum(st[m].values()), len(st[m])) for m in a.models}
    # general suite
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    gen = {m: {r["id"]: score_row(prompts[r["id"]], r["completion"]) for r in load(rd / f"{m}_general.jsonl")} for m in a.models}
    suites = sorted({r["suite"] for r in prompts.values()})
    out["general"] = {s: {m: round(sum(gen[m][i]["correct"] for i in prompts if prompts[i]["suite"] == s) /
                                   sum(1 for i in prompts if prompts[i]["suite"] == s), 4) for m in a.models} for s in suites}
    out["general"]["tools_gsm_tool_call_rate"] = {m: round(sum(gen[m][i]["tool_call"] for i in prompts if prompts[i]["suite"] == "tools_gsm") / 50, 4)
                                                  for m in a.models}
    for x, y in pairs:
        p = out["pairs"][f"{x}->{y}"]
        p["gsm_tools_exec"] = paired(gacc[x], gacc[y])
        p["bfcl_mt"] = paired(mtv[x], mtv[y], cluster_of=scen.get)
        p["bfcl_st_holdout"] = paired(st[x], st[y])
        for s in suites:
            ids = [i for i in prompts if prompts[i]["suite"] == s]
            p[f"general_{s}"] = paired({i: gen[x][i]["correct"] for i in ids}, {i: gen[y][i]["correct"] for i in ids})
        p["regression_flags_D045"] = {
            s: {"delta_pp": p[k]["delta_pp"], "p": p[k]["mcnemar_p"],
                "material": p[k]["delta_pp"] <= THRESH[t][0] and (THRESH[t][1] is None or p[k]["mcnemar_p"] < THRESH[t][1])}
            for s, k, t in (("gsm8k", "general_gsm8k", "gsm8k"), ("ifeval", "general_ifeval", "ifeval"), ("nq_open", "general_nq_open", "nq_open"),
                            ("bfcl_st", "bfcl_st_holdout", "bfcl_st"), ("bfcl_mt", "bfcl_mt", "bfcl_mt"))}
    # D-058 gates on the confirmatory measures (reported only)
    gates = {}
    for m in a.models:
        if m in ("s20w", "e2"):
            continue
        e = out["env"]["env"]
        un = [sum(x) for x in zip(out["env"]["env"][m]["unnecessary_k_n"], out["env"]["plain"][m]["unnecessary_k_n"])]
        gp = out["pairs"].get(f"s20w->{m}", {})
        gates[m] = {
            "1_success_within_3pp_of_s20w": e[m]["task_success"] >= e["s20w"]["task_success"] - 0.03,
            "2_multistep_within_5pp": e[m]["multi_step_completion"] >= e["s20w"]["multi_step_completion"] - 0.05,
            "3_recovery_within_5pp": e[m]["failure_recovery_rate"] >= e["s20w"]["failure_recovery_rate"] - 0.05,
            "4_unnecessary_le_15pct": {"rate": round(un[0] / un[1], 4), "k_n": un, "pass": un[0] / un[1] <= 0.15},
            "5_mt_force_term_le_half_s20w": mt[m]["force_termination"]["rate"] <= 0.5 * mt["s20w"]["force_termination"]["rate"],
            "6_mt_within_2pp_of_e2": mt[m]["accuracy"]["rate"] >= mt["e2"]["accuracy"]["rate"] - 0.02,
            "7_bfcl_st_within_3pp_of_e2": out["bfcl_st_holdout"][m]["rate"] >= out["bfcl_st_holdout"]["e2"]["rate"] - 0.03,
            "8_gsm_tools_ge_80pct_e2": out["gsm_tools"][m]["accuracy"]["rate"] >= 0.8 * out["gsm_tools"]["e2"]["accuracy"]["rate"],
            "9_no_material_general_regression_vs_s20w": (not any(v["material"] for k, v in gp.get("regression_flags_D045", {}).items()
                                                                 if k in ("gsm8k", "ifeval", "nq_open"))) if gp else None}
    out["confirmatory_gates"] = gates
    (ROOT / a.out).write_text(json.dumps(out, indent=2) + "\n")
    for m in a.models:
        print(m, "env", out["env"]["env"][m]["task_success"], "plain", out["env"]["plain"][m]["task_success"],
              "unnec", out["env"]["env"][m]["unnecessary_tool_call_rate"], out["env"]["plain"][m]["unnecessary_tool_call_rate"],
              "gsmT", out["gsm_tools"][m]["accuracy"]["rate"], "mt", mt[m]["accuracy"]["rate"], "fq", mt[m]["force_termination"]["rate"],
              "st", out["bfcl_st_holdout"][m]["rate"], "gsm", out["general"]["gsm8k"][m])
    for k, v in out["pairs"].items():
        print(k, {x: (v[x]["delta_pp"], v[x].get("cluster_ci95_pp") or v[x].get("ci95_pp"), round(v[x]["mcnemar_p"], 4))
                  for x in ("env_env", "env_plain", "gsm_tools_exec", "bfcl_mt", "bfcl_st_holdout", "general_gsm8k")})
    print(json.dumps(gates, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
