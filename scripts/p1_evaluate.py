"""Phase 1: score all baseline runs and write the deliverables.

Inputs : results/p1_runs/*.jsonl (vLLM outputs copied from gpu-node-1), frozen splits.
Outputs: results/P1_baseline_metrics.json, results/P1_predictions.jsonl,
         results/P1_error_analysis.csv, results/P1_real_scorer_agreement.json

Primary metric: OFFICIAL BFCL AST verdict (bfcl_eval @ 6ea5797) on the frozen holdout,
native Qwen chat-template prompts. Custom-scorer metrics give the breakdown; schema validity
is reported separately from BFCL correctness.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402
from src.evaluation.scorer import aggregate, score_bfcl  # noqa: E402

RUNS = ROOT / "results" / "p1_runs"
RES = ROOT / "results"
B = 10_000
SEED = 42

CONDITIONS = {
    # name: (run files, description)
    "native": (["p1c_pilot_dev_native", "p1d_full_holdout_native"],
               "Qwen2.5 native chat template, canonical JSON-Schema tools (PRIMARY)"),
    "bfcl_prompt": (["p1d_full_all_bfclprompt"],
                    "BFCL official Qwen-FC prompt format (secondary, leaderboard comparability)"),
}


def load_rows(name: str) -> list[dict]:
    return [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]


def official_scores(name: str) -> dict[str, dict]:
    out = RUNS / f"{name}.official.jsonl"
    if not out.exists():
        subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "-I", str(ROOT / "scripts/official_bfcl_score.py"),
                        str(RUNS / f"{name}.jsonl"), str(out), "--verify-data"], check=True)
    return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}


def boot_ci(xs: list[float], rnd: random.Random) -> list[float]:
    n = len(xs)
    if not n:
        return [None, None]
    means = sorted(sum(xs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(means[int(0.025 * B)], 4), round(means[int(0.975 * B) - 1], 4)]


def gpu_peak(name: str) -> dict:
    p = RUNS / f"{name}.gpu.csv"
    mem, util, power = [], [], []
    for row in csv.reader(p.read_text().splitlines()):
        try:
            mem.append(int(row[1].strip().split()[0]))
            util.append(int(row[2].strip().split()[0]))
            power.append(float(row[3].strip().split()[0]))
        except (IndexError, ValueError):
            continue
    return {"peak_memory_mib": max(mem), "samples": len(mem), "mean_util_pct": round(sum(util) / len(util), 1),
            "peak_power_w": max(power)}


def main() -> int:
    samples = {s["sample_id"]: s for s in load_bfcl()[0]}
    splits = json.loads((ROOT / "data/splits/bfcl_v4_p1_splits.json").read_text())
    rnd = random.Random(SEED)
    metrics: dict = {"primary_metric": "official BFCL AST accuracy, native prompt, frozen holdout",
                     "split_hash": splits["split_hash"], "conditions": {}, "runs": {}}
    pred_f = (RES / "P1_predictions.jsonl").open("w")
    err_rows = []
    agreement = {}

    for cond, (runs, desc) in CONDITIONS.items():
        rows = [r for name in runs for r in load_rows(name)]
        off = {}
        for name in runs:
            off.update(official_scores(name))
        scored = []
        agree = collections.Counter()
        for r in rows:
            s = samples[r["sample_id"]]
            cu = score_bfcl(s, r["completion"], r["finish_reason"], parse_mode="bfcl")
            le = score_bfcl(s, r["completion"], r["finish_reason"], parse_mode="lenient")
            o = off[r["id"]]
            cu["official_valid"] = o["valid"]
            cu["official_error_type"] = o["error_type"]
            cu["lenient_correct"] = le["correct"]
            cu["split"] = r["split"]
            cu["n_prompt_tokens"] = r["n_prompt_tokens"]
            cu["n_output_tokens"] = r["n_output_tokens"]
            agree["n"] += 1
            agree["agree_bfcl_mode"] += cu["correct"] == o["valid"]
            agree["agree_lenient_mode"] += le["correct"] == o["valid"]
            scored.append(cu)
            pred_f.write(json.dumps({
                "condition": cond, "sample_id": r["sample_id"], "id": r["id"], "category": r["category"],
                "split": r["split"], "prompt_sha256": r["prompt_sha256"], "completion": r["completion"],
                "finish_reason": r["finish_reason"], "n_prompt_tokens": r["n_prompt_tokens"],
                "n_output_tokens": r["n_output_tokens"], "official_valid": o["valid"],
                "official_error_type": o["error_type"], "custom_correct": cu["correct"],
                "lenient_correct": le["correct"], "primary_error": cu["primary_error"],
                "error_category": cu["error_category"], "error_flags": cu["error_flags"],
                "parse_errors": cu["parse_errors"], "parse_flags": cu["parse_flags"],
                "pred_calls": cu["pred_calls"]}, ensure_ascii=False) + "\n")
            if cond == "native" and not o["valid"]:
                err_rows.append({
                    "sample_id": r["sample_id"], "split": r["split"], "category": r["category"],
                    "task_type": cu["task_type"], "error_category": cu["error_category"] or "unexplained",
                    "primary_error": cu["primary_error"], "error_flags": "|".join(cu["error_flags"]),
                    "official_error_type": o["error_type"], "finish_reason": r["finish_reason"],
                    "n_calls": cu["n_calls"], "n_gold_calls": cu.get("n_gold_calls", 0),
                    "lenient_correct": le["correct"],
                    "completion_excerpt": r["completion"][:300].replace("\n", "\\n")})
        agreement[cond] = {k: v for k, v in agree.items()} | {
            "agreement_bfcl_mode": round(agree["agree_bfcl_mode"] / agree["n"], 5),
            "agreement_lenient_mode": round(agree["agree_lenient_mode"] / agree["n"], 5)}

        def report(sub: list[dict]) -> dict:
            agg = aggregate(sub)
            ov = agg["overall"]
            off_acc = [float(x["official_valid"]) for x in sub]
            ov["official_accuracy"] = sum(off_acc) / len(off_acc)
            ov["official_accuracy_ci95"] = boot_ci(off_acc, rnd)
            ov["lenient_accuracy"] = sum(x["lenient_correct"] for x in sub) / len(sub)
            ov["prompt_tokens_total"] = sum(x["n_prompt_tokens"] for x in sub)
            ov["output_tokens_total"] = sum(x["n_output_tokens"] for x in sub)
            ov["output_tokens_mean"] = round(ov["output_tokens_total"] / len(sub), 1)
            ov["max_prompt_tokens"] = max(x["n_prompt_tokens"] for x in sub)
            for c, d in agg["per_category"].items():
                cs = [x for x in sub if x["category"] == c]
                acc = [float(x["official_valid"]) for x in cs]
                d["official_accuracy"] = sum(acc) / len(acc)
                d["official_accuracy_ci95"] = boot_ci(acc, rnd)
                d["lenient_accuracy"] = sum(x["lenient_correct"] for x in cs) / len(cs)
            agg["overall"]["official_macro_accuracy"] = sum(
                d["official_accuracy"] for d in agg["per_category"].values()) / len(agg["per_category"])
            return agg

        cm = {"description": desc, "runs": runs}
        for split_name in ("holdout", "dev", "all"):
            sub = [x for x in scored if split_name == "all" or x["split"] == split_name]
            if sub:
                cm[split_name] = report(sub)
        metrics["conditions"][cond] = cm
    pred_f.close()

    # run-level metadata: timings, tokens, GPU memory
    for name in ["p1b_smoke_native", "p1c_pilot_dev_native", "p1d_full_holdout_native",
                 "p1d_full_all_bfclprompt", "p1x_determinism_dev_native", "p1x_latency_smoke_native"]:
        meta = json.loads((RUNS / f"{name}.jsonl.meta.json").read_text())
        meta["gpu"] = {"device": meta["gpu"], **gpu_peak(name)}
        metrics["runs"][name] = meta

    # determinism: identical prompts, identical batch -> identical text? and batch vs sequential
    a = {r["sample_id"]: r["completion"] for r in load_rows("p1c_pilot_dev_native")}
    b = {r["sample_id"]: r["completion"] for r in load_rows("p1x_determinism_dev_native")}
    sm = {r["sample_id"]: r["completion"] for r in load_rows("p1b_smoke_native")}
    sq = {r["sample_id"]: r["completion"] for r in load_rows("p1x_latency_smoke_native")}
    smoke_off = official_scores("p1b_smoke_native")
    seq_off = official_scores("p1x_latency_smoke_native")
    metrics["determinism"] = {
        "dev_rerun_same_batch_identical_text": sum(a[k] == b[k] for k in a) / len(a),
        "smoke_batch_vs_sequential_identical_text": sum(sm[k] == sq[k] for k in sm) / len(sm),
        "smoke_batch_vs_sequential_same_official_verdict":
            sum(smoke_off[i]["valid"] == seq_off[i]["valid"] for i in smoke_off) / len(smoke_off),
        "smoke_official_accuracy_batch": sum(x["valid"] for x in smoke_off.values()) / len(smoke_off),
        "smoke_official_accuracy_sequential": sum(x["valid"] for x in seq_off.values()) / len(seq_off),
    }
    metrics["real_prediction_scorer_agreement"] = agreement
    metrics["provenance"] = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "model_safetensors_sha256": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        "benchmark": "BFCL v4 single-turn, ShishirPatil/gorilla@6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
        "official_scorer": "bfcl_eval @ same commit; QwenFCHandler.decode_ast; Qwen3-1.7B-FC registry entry",
        "prompts_manifest": json.loads((ROOT / "data/processed/p1_prompts_manifest.json").read_text()),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                     cwd=ROOT).stdout.strip(),
    }
    (RES / "P1_baseline_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (RES / "P1_real_scorer_agreement.json").write_text(json.dumps(agreement, indent=2) + "\n")
    with (RES / "P1_error_analysis.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(err_rows[0]))
        w.writeheader()
        w.writerows(err_rows)
    h = metrics["conditions"]["native"]["holdout"]["overall"]
    print("native holdout official acc %.4f CI %s; lenient %.4f; agreement %s" % (
        h["official_accuracy"], h["official_accuracy_ci95"], h["lenient_accuracy"], agreement))
    print("determinism", metrics["determinism"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
