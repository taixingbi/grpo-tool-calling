"""Phase 4 final comparison (CPU, after window 6). Every model is from the same window.
Pairs (D-045): each arm vs its starting checkpoint, and each trained model vs Base.
  environment: dev + pooled holdouts, paired McNemar + template-cluster CI (scripts/p3_evaluate.py)
  general suite: GSM8K / IFEval / NQ-Open (+ tool-available variants), paired McNemar
  BFCL single-turn dev (300, official scorer), paired McNemar + bootstrap CI
  BFCL multi-turn (800 entries), scenario-cluster CI
Writes results/P4_comparison.json. Usage: python scripts/p4_final_compare.py [--run-dir results/p4_runs/w6]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p2_evaluate import mcnemar_exact, official  # noqa: E402

PY = [str(ROOT / ".venv/bin/python"), "-I"]
BFCL = [str(ROOT / ".venv-bfcl/bin/python"), "-I"]
MODELS = ["base", "e2", "c040", "d020", "e", "f030"]
ARMS = {"C": ("base", "c040"), "D": ("e2", "d020"), "E": ("e2", "e"), "F": ("e", "f030")}
# D-045 material-regression thresholds (selected checkpoint vs its start)
THRESH = {"gsm8k": (-3.0, 0.05), "ifeval": (-5.0, None), "nq_open": (-5.0, None), "bfcl_st": (-3.0, None), "bfcl_mt": (-2.0, None)}


def run(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def pairs():
    out = [(a, b, f"arm_{k}_vs_start") for k, (a, b) in ARMS.items()]
    out += [("base", m, "vs_base") for m in MODELS if m not in ("base", "c040")]
    return out


def boot_ci(diffs, clusters=None, B=10000, seed=0):
    rnd = random.Random(seed)
    if clusters is None:
        clusters = {i: [i] for i in range(len(diffs))}
    keys = sorted(clusters)
    ds = []
    for _ in range(B):
        pick = [i for k in (rnd.choice(keys) for _ in keys) for i in clusters[k]]
        ds.append(100 * sum(diffs[i] for i in pick) / len(pick))
    ds.sort()
    return [round(ds[int(.025 * B)], 2), round(ds[int(.975 * B) - 1], 2)]


def paired(A: dict, B: dict, cluster_of=None):
    ids = sorted(A)
    assert set(ids) == set(B)
    d = [float(B[i]) - float(A[i]) for i in ids]
    fixed = sum(not A[i] and B[i] for i in ids)
    broken = sum(A[i] and not B[i] for i in ids)
    cl = None
    if cluster_of:
        cl = collections.defaultdict(list)
        for k, i in enumerate(ids):
            cl[cluster_of(i)].append(k)
    return {"n": len(ids), "ref": round(sum(map(float, A.values())) / len(ids), 4), "new": round(sum(map(float, B.values())) / len(ids), 4),
            "delta_pp": round(100 * sum(d) / len(d), 2), "ci95_pp": boot_ci(d, cl), "fixed": fixed, "broken": broken,
            "mcnemar_p": mcnemar_exact(fixed, broken), **({"n_clusters": len(cl)} if cl else {})}


def env(rd: Path, tmp: Path):
    res = {}
    runs = [f"{m}={rd}/{m}_env.jsonl" for m in MODELS]
    run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl", "--runs", *runs, "--out", str(tmp / "env_all.json")])
    allm = json.loads((tmp / "env_all.json").read_text())["models"]
    keys = ["task_success", "incorrect_refusal_rate", "semantic_argument_accuracy", "optional_filter_hallucination_rate",
            "unnecessary_tool_call_rate", "unnecessary_clarification_rate", "multi_step_completion", "failure_recovery_rate",
            "unintended_state_modification_rate"]
    res["models"] = {}
    for m in MODELS:
        res["models"][m] = {}
        for sp in ("dev", "all_holdouts", "holdout_id", "holdout_unseen_family", "holdout_unseen_tool"):
            blk = allm[m].get(sp)
            if not isinstance(blk, dict):
                continue
            row = {k: (blk[k]["rate"] if isinstance(blk.get(k), dict) else blk.get(k)) for k in keys}
            row["tool_call_recall"] = blk["invocation"]["recall"]
            row["n"] = blk["n"]
            res["models"][m][sp] = row
        res["models"][m]["by_category_dev_plus_holdouts"] = {c: v["rate"] for c, v in allm[m]["by_category"].items()}
        res["models"][m]["target_families_dev_plus_holdouts"] = {f: f"{v['k']}/{v['n']}" for f, v in allm[m]["by_family"].items()
                                                   if f[:2] in ("C1", "C2", "G1", "G6")}
    res["pairs"] = {}
    for a, b, tag in pairs():
        out = tmp / f"env_{a}_{b}.json"
        run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl", "--runs",
                  f"{a}={rd}/{a}_env.jsonl", f"{b}={rd}/{b}_env.jsonl", "--compare", a, b, "--out", str(out)])
        c = json.loads(out.read_text())["comparison"]
        res["pairs"][f"{a}->{b}"] = {"tag": tag, **{k: v for k, v in c.items() if k not in ("ref", "new") and isinstance(v, dict)
                                                    and "delta_pp" in v}}
    return res


def general(rd: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts.p3_general_suite import OUT, score_row
    prompts = {r["id"]: r for r in map(json.loads, open(OUT))}
    per = {}
    for m in MODELS:
        rows = {r["id"]: r for r in map(json.loads, open(rd / f"{m}_general.jsonl"))}
        assert set(rows) == set(prompts), m
        per[m] = {i: score_row(prompts[i], rows[i]["completion"])["correct"] for i in prompts}
    suites = sorted({r["suite"] for r in prompts.values()})
    res = {"accuracy": {}, "pairs": {}}
    for s in suites:
        ids = [i for i in prompts if prompts[i]["suite"] == s]
        res["accuracy"][s] = {m: round(sum(per[m][i] for i in ids) / len(ids), 4) for m in MODELS} | {"n": len(ids)}
        for a, b, tag in pairs():
            res["pairs"].setdefault(f"{a}->{b}", {"tag": tag})[s] = paired({i: per[a][i] for i in ids}, {i: per[b][i] for i in ids})
    return res


def bfcl_st(rd: Path):
    per = {}
    for m in MODELS:
        off = official(rd / f"p4_w6_bfclst_{m}.jsonl")
        per[m] = {i: bool(r["valid"]) for i, r in off.items()}
    res = {"accuracy": {m: round(sum(per[m].values()) / len(per[m]), 4) for m in MODELS}, "n": len(per["base"]), "pairs": {}}
    for a, b, tag in pairs():
        res["pairs"][f"{a}->{b}"] = {"tag": tag, **paired(per[a], per[b])}
    return res


def bfcl_mt(rd: Path):
    entries = ROOT / "data/processed/p3/bfcl_mt_entries.jsonl"
    S = {}
    for m in MODELS:
        dst = rd / f"{m}_bfcl_mt.scored.jsonl"
        run(BFCL + ["scripts/bfcl_mt/score.py", "score", str(entries), str(rd / f"{m}_bfcl_mt.jsonl"), str(dst)])
        S[m] = {r["id"]: r for r in map(json.loads, open(dst))}
    scen = {i: r["scenario"] for i, r in S["base"].items()}
    res = {"accuracy": {m: round(sum(r["valid"] for r in S[m].values()) / len(S[m]), 4) for m in MODELS}, "n": len(S["base"]),
           "by_variant": {}, "pairs": {}}
    for v in sorted({r["variant"] for r in S["base"].values()}):
        ids = [i for i in S["base"] if S["base"][i]["variant"] == v]
        res["by_variant"][v] = {m: round(sum(S[m][i]["valid"] for i in ids) / len(ids), 4) for m in MODELS}
    for a, b, tag in pairs():
        res["pairs"][f"{a}->{b}"] = {"tag": tag, **paired({i: bool(S[a][i]["valid"]) for i in S[a]},
                                                          {i: bool(S[b][i]["valid"]) for i in S[b]}, cluster_of=scen.get)}
        res["pairs"][f"{a}->{b}"]["note"] = "CI clustered by scenario; McNemar p is naive (variants correlated)"
    return res


def regression_flags(gen, st, mt):
    flags = {}
    for k, (a, b) in ARMS.items():
        key = f"{a}->{b}"
        f = {}
        for s in ("gsm8k", "ifeval", "nq_open"):
            p = gen["pairs"][key][s]
            th, pth = THRESH[s]
            f[s] = {"delta_pp": p["delta_pp"], "p": p["mcnemar_p"],
                    "material": p["delta_pp"] <= th and (pth is None or p["mcnemar_p"] < pth)}
        for s, src in (("bfcl_st", st), ("bfcl_mt", mt)):
            p = src["pairs"][key]
            f[s] = {"delta_pp": p["delta_pp"], "p": p["mcnemar_p"], "material": p["delta_pp"] <= THRESH[s][0]}
        f["any_material"] = any(v["material"] for v in f.values() if isinstance(v, dict))
        flags[k] = f
    return flags


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/p4_runs/w6")
    ap.add_argument("--out", default="results/P4_comparison.json")
    a = ap.parse_args()
    rd = ROOT / a.run_dir
    tmp = rd / "_eval"
    tmp.mkdir(exist_ok=True)
    out = {"window": a.run_dir, "models": MODELS, "arms": {k: {"start": s, "selected": n} for k, (s, n) in ARMS.items()},
           "selection": "D-047 (dev only)", "thresholds": "D-045"}
    out["environment"] = env(rd, tmp)
    out["general"] = general(rd)
    out["bfcl_single_turn_dev"] = bfcl_st(rd)
    out["bfcl_multi_turn"] = bfcl_mt(rd)
    out["regression_flags"] = regression_flags(out["general"], out["bfcl_single_turn_dev"], out["bfcl_multi_turn"])
    (ROOT / a.out).write_text(json.dumps(out, indent=2) + "\n")
    e = out["environment"]
    for m in MODELS:
        print(m, {sp: e["models"][m].get(sp, {}).get("task_success") for sp in ("dev", "all_holdouts")},
              "bfcl_st", out["bfcl_single_turn_dev"]["accuracy"][m], "bfcl_mt", out["bfcl_multi_turn"]["accuracy"][m],
              {s: out["general"]["accuracy"][s][m] for s in out["general"]["accuracy"]})
    print(json.dumps(out["regression_flags"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
