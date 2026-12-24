"""Phase 4-E final comparison (CPU, after the final window) -> results/P4E_comparison.json.
  python scripts/p4e_final_compare.py --run-dir results/p4e_runs/w4 --full e2 s20w ge010 --env-only base d020 e f030 \
      --pairs e2:s20w e2:ge010 s20w:gs010 e:s20w
Environment (dev + confirmatory set, run once after selection): every model, same window, paired McNemar and
template-cluster CI (scripts/p3_evaluate.py on the confirmatory task file).
General suite, BFCL single-turn dev (official), BFCL multi-turn: 'full' models from this window; 'env-only' models
(frozen Phase 4 checkpoints) from Phase 4 window 6, marked cross-window. D-045 regression thresholds vs the start."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p2_evaluate import official  # noqa: E402
from scripts.p4_final_compare import THRESH, paired  # noqa: E402

PY = [str(ROOT / ".venv/bin/python"), "-I"]
BFCL = [str(ROOT / ".venv-bfcl/bin/python"), "-I"]
W6 = ROOT / "results/p4_runs/w6"
CONFIRM = ROOT / "data/processed/p4e/confirm_tasks.jsonl"
KEYS = ["task_success", "incorrect_refusal_rate", "semantic_argument_accuracy", "optional_filter_hallucination_rate",
        "unnecessary_tool_call_rate", "unnecessary_clarification_rate", "multi_step_completion", "failure_recovery_rate",
        "unintended_state_modification_rate"]


def run(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def split_env(rd: Path, m: str, tmp: Path):
    """dev rollouts (Phase 3 task file, dev split) and confirmatory rollouts (P4-E confirm file) are separate jobs."""
    return rd / f"{m}_dev.jsonl", rd / f"{m}_confirm.jsonl"


def env_block(tasks: Path, runs: dict, pairs: list, tmp: Path, tag: str):
    out = tmp / f"env_{tag}.json"
    run(PY + ["scripts/p3_evaluate.py", "--tasks", str(tasks), "--runs", *[f"{k}={v}" for k, v in runs.items()], "--out", str(out)])
    allm = json.loads(out.read_text())["models"]
    res = {"models": {}, "pairs": {}}
    for m in runs:
        res["models"][m] = {}
        for sp, blk in allm[m].items():
            if isinstance(blk, dict) and "task_success" in blk:
                res["models"][m][sp] = {k: (blk[k]["rate"] if isinstance(blk.get(k), dict) else blk.get(k)) for k in KEYS} | {
                    "n": blk["n"], "tool_call_recall": blk["invocation"]["recall"],
                    "max_turn_terminations": blk["failure_reasons"].get("limit:max_turns", 0)}
        res["models"][m]["by_category"] = {c: v["rate"] for c, v in allm[m]["by_category"].items()}
        res["models"][m]["target_families"] = {f: f"{v['k']}/{v['n']}" for f, v in allm[m]["by_family"].items() if f[:2] in ("C1", "C2", "G1", "G6")}
    for a, b in pairs:
        o = tmp / f"cmp_{tag}_{a}_{b}.json"
        run(PY + ["scripts/p3_evaluate.py", "--tasks", str(tasks), "--runs", f"{a}={runs[a]}", f"{b}={runs[b]}", "--compare", a, b, "--out", str(o)])
        c = json.loads(o.read_text())["comparison"]
        res["pairs"][f"{a}->{b}"] = {k: v for k, v in c.items() if isinstance(v, dict) and "delta_pp" in v}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--full", nargs="+", required=True)
    ap.add_argument("--env-only", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="+", required=True, help="start:new")
    ap.add_argument("--starts", nargs="*", default=[], help="new:start for regression flags")
    ap.add_argument("--out", default="results/P4E_comparison.json")
    a = ap.parse_args()
    rd = ROOT / a.run_dir
    tmp = rd / "_eval"
    tmp.mkdir(exist_ok=True)
    models = a.full + a.env_only
    pairs = [tuple(p.split(":")) for p in a.pairs]
    dev_runs, conf_runs = {}, {}
    for m in models:
        dev_runs[m], conf_runs[m] = split_env(rd, m, tmp)
    out = {"run_dir": a.run_dir, "full_models": a.full, "env_only_models": a.env_only,
           "selection": "D-052/D-053 (dev only)", "confirmatory_set": "data/processed/p4e/confirm_tasks.jsonl (D-050), evaluated once",
           "dev": env_block(ROOT / "data/processed/p3/tasks_full.jsonl", dev_runs, pairs, tmp, "dev"),
           "confirm": env_block(CONFIRM, conf_runs, pairs, tmp, "confirm")}
    # general / BFCL: this window for full models, Phase 4 window 6 for env-only (cross-window)
    from scripts.p3_general_suite import OUT as GEN, score_row
    prompts = {r["id"]: r for r in map(json.loads, open(GEN))}
    W1 = ROOT / "results/p4e_runs/w1"

    def source(m):  # (dir, BFCL-ST prefix): this window for full models; otherwise P4 window 6, else P4-E window 1
        if m in a.full:
            return rd, "p4e_w4_bfclst_"
        return (W6, "p4_w6_bfclst_") if (W6 / f"{m}_general.jsonl").exists() else (W1, "p4e_w1_bfclst_")
    src = {m: source(m) for m in models}
    out["aux_sources"] = {m: str(src[m][0].relative_to(ROOT)) for m in models}
    gen, st, mt = {}, {}, {}
    entries = ROOT / "data/processed/p3/bfcl_mt_entries.jsonl"
    for m in models:
        d, pre = src[m]
        rows = {r["id"]: r for r in map(json.loads, open(d / f"{m}_general.jsonl"))}
        gen[m] = {i: score_row(prompts[i], rows[i]["completion"]) for i in prompts}
        st[m] = {i: bool(r["valid"]) for i, r in official(d / f"{pre}{m}.jsonl").items()}
        if not (d / f"{m}_bfcl_mt.jsonl").exists():
            continue  # no BFCL multi-turn run for this model (s20: window 1 had none)
        dst = d / f"{m}_bfcl_mt.scored.jsonl"
        if not dst.exists():
            run(BFCL + ["scripts/bfcl_mt/score.py", "score", str(entries), str(d / f"{m}_bfcl_mt.jsonl"), str(dst)])
        mt[m] = {r["id"]: r for r in map(json.loads, open(dst))}
    suites = sorted({r["suite"] for r in prompts.values()})
    out["general"] = {"accuracy": {s: {m: round(sum(gen[m][i]["correct"] for i in prompts if prompts[i]["suite"] == s) /
                                                 sum(1 for i in prompts if prompts[i]["suite"] == s), 4) for m in models} for s in suites},
                      "tools_gsm_tool_call_rate": {m: round(sum(gen[m][i]["tool_call"] for i in prompts if prompts[i]["suite"] == "tools_gsm") /
                                                            sum(1 for i in prompts if prompts[i]["suite"] == "tools_gsm"), 4) for m in models},
                      "pairs": {}}
    out["bfcl_single_turn_dev"] = {"accuracy": {m: round(sum(st[m].values()) / len(st[m]), 4) for m in models}, "pairs": {}}
    scen = {i: r["scenario"] for i, r in mt[a.full[0]].items()}
    out["bfcl_multi_turn"] = {"accuracy": {m: round(sum(r["valid"] for r in mt[m].values()) / len(mt[m]), 4) for m in mt}, "pairs": {}}
    for x, y in pairs:
        key = f"{x}->{y}"
        cross = (x in a.env_only) != (y in a.env_only)
        for s in suites:
            ids = [i for i in prompts if prompts[i]["suite"] == s]
            out["general"]["pairs"].setdefault(key, {"cross_window": cross})[s] = paired({i: gen[x][i]["correct"] for i in ids}, {i: gen[y][i]["correct"] for i in ids})
        out["bfcl_single_turn_dev"]["pairs"][key] = {"cross_window": cross, **paired(st[x], st[y])}
        if x in mt and y in mt:
            out["bfcl_multi_turn"]["pairs"][key] = {"cross_window": cross, **paired({i: bool(mt[x][i]["valid"]) for i in mt[x]},
                                                                                    {i: bool(mt[y][i]["valid"]) for i in mt[y]}, cluster_of=scen.get)}
    flags = {}
    for p in a.starts:
        new, start = p.split(":")
        key = f"{start}->{new}"
        f = {}
        for s in ("gsm8k", "ifeval", "nq_open"):
            q = out["general"]["pairs"][key][s]
            th, pth = THRESH[s]
            f[s] = {"delta_pp": q["delta_pp"], "p": q["mcnemar_p"], "material": q["delta_pp"] <= th and (pth is None or q["mcnemar_p"] < pth)}
        for s, blk in (("bfcl_st", out["bfcl_single_turn_dev"]), ("bfcl_mt", out["bfcl_multi_turn"])):
            q = blk["pairs"][key]
            f[s] = {"delta_pp": q["delta_pp"], "p": q["mcnemar_p"], "material": q["delta_pp"] <= THRESH[s][0]}
        f["any_material"] = any(v["material"] for v in f.values() if isinstance(v, dict))
        flags[key] = f
    out["regression_flags"] = flags
    (ROOT / a.out).write_text(json.dumps(out, indent=2) + "\n")
    for m in models:
        print(m, "dev", out["dev"]["models"][m]["dev"]["task_success"], "confirm", out["confirm"]["models"][m]["all_holdouts"]["task_success"],
              "bfcl_st", out["bfcl_single_turn_dev"]["accuracy"][m], "mt", out["bfcl_multi_turn"]["accuracy"].get(m),
              "gsm", out["general"]["accuracy"]["gsm8k"][m])
    for k, v in out["confirm"]["pairs"].items():
        print("confirm", k, {x: v["all_holdouts"][x] for x in ("delta_pp", "cluster_ci95_pp", "mcnemar_p")})
    print(json.dumps(flags, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
