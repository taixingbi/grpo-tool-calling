"""Phase 2 evaluation: score prediction files, compare against the base model (E0) on identical
samples, and write metrics + failure transitions.

  python -I scripts/p2_evaluate.py --split dev --out results/P2_ablation_metrics.json \
      --transitions results/P2_failure_transitions.csv  E0=results/p1_runs/p1c_pilot_dev_native.jsonl \
      E1=results/p2_runs/w2/p2_E1_dev.jsonl ...

The first run named is the reference for paired statistics and transitions.
Verdict = OFFICIAL BFCL AST checker (bfcl_eval @ 6ea5797); breakdowns from the custom scorer
(bfcl parse mode, 100% agreement on real predictions in P1).

Tool invocation as binary classification: actual positive = the sample needs >= 1 call (every
non-irrelevance category); predicted positive = the completion contains >= 1 parsed tool call.
This is separate from tool *selection* (right tool among invoked) and argument correctness.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402
from src.evaluation.scorer import aggregate, score_bfcl  # noqa: E402

B, SEED = 10_000, 42
PARALLEL = {"parallel", "parallel_multiple", "live_parallel", "live_parallel_multiple"}
GROUPS = {  # transition groups (brief §8) -> custom-scorer error categories
    "unnecessary_tool_call": {"unnecessary_tool_call"},
    "missing_tool_call": {"missing_tool_call"},
    "wrong_tool_selection": {"incorrect_tool_selection", "hallucinated_tool"},
    "wrong_argument_value": {"incorrect_argument_value", "missing_required_argument", "invalid_argument_type"},
    "parallel_call_error": {"parallel_call_error"},
    "formatting_error": {"output_formatting_error", "context_or_generation_truncation"},
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}


def official(path: Path) -> dict[str, dict]:
    out = path.with_suffix(".official.jsonl")
    if not out.exists():
        subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "-I", str(ROOT / "scripts/official_bfcl_score.py"),
                        str(path), str(out), "--verify-data"], check=True)
    return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}


def boot(xs, rnd):
    n = len(xs)
    m = sorted(sum(xs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(m[int(.025 * B)], 4), round(m[int(.975 * B) - 1], 4)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on discordant pairs (b: ref wrong->new right, c: reverse)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_boot_diff(a, b, rnd):
    n = len(a)
    d = sorted(sum(b[i] - a[i] for i in (rnd.randrange(n) for _ in range(n))) / n for _ in range(B))
    return [round(d[int(.025 * B)], 4), round(d[int(.975 * B) - 1], 4)]


def score_run(path: Path, samples: dict, split: str | None):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if split:
        rows = [r for r in rows if r["split"] == split]
    off = official(path)
    out = []
    for r in rows:
        s = samples[r["sample_id"]]
        cu = score_bfcl(s, r["completion"], r["finish_reason"], parse_mode="bfcl")
        cu.update(official_valid=off[r["id"]]["valid"], official_error_type=off[r["id"]]["error_type"],
                  split=r["split"], n_prompt_tokens=r["n_prompt_tokens"], n_output_tokens=r["n_output_tokens"],
                  completion=r["completion"])
        out.append(cu)
    meta_p = Path(str(path) + ".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return out, meta


def metrics(rows: list[dict], meta: dict, rnd) -> dict:
    agg = aggregate(rows)
    ov = agg["overall"]
    acc = [float(r["official_valid"]) for r in rows]
    need = [r for r in rows if r["needs_call"]]
    nt = [r for r in rows if not r["needs_call"]]
    par = [r for r in rows if r["category"] in PARALLEL]
    tp = sum(r["n_calls"] > 0 for r in need)
    fn = len(need) - tp
    fp = sum(r["n_calls"] > 0 for r in nt)
    tn = len(nt) - fp
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    invoked_need = [r for r in need if r["n_calls"] > 0]
    m = {
        "n": len(rows),
        "official_accuracy": sum(acc) / len(acc), "official_accuracy_ci95": boot(acc, rnd),
        "tool_required_accuracy": sum(r["official_valid"] for r in need) / len(need),
        "no_tool_accuracy": sum(r["official_valid"] for r in nt) / len(nt),
        "tool_selection_accuracy": ov["tool_selection_accuracy"],
        "argument_value_accuracy": ov["argument_accuracy"],
        "joint_tool_argument_accuracy": ov["joint_accuracy"],
        "accuracy_given_invoked_on_tool_required": (sum(r["official_valid"] for r in invoked_need) / len(invoked_need)
                                                    if invoked_need else None),
        "json_validity": ov["json_validity"], "schema_validity": ov["schema_validity"],
        "parallel_call_accuracy": sum(r["official_valid"] for r in par) / len(par) if par else None,
        "hallucinated_tool_rate": ov["hallucination_rate"],
        "unnecessary_tool_call_rate": fp / len(nt) if nt else None,
        "missing_tool_call_rate": fn / len(need) if need else None,
        "truncation_rate": ov["truncation_rate"],
        "invocation": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1,
                       "invocation_rate": (tp + fp) / len(rows)},
        "tokens": {"prompt_mean": sum(r["n_prompt_tokens"] for r in rows) / len(rows),
                   "output_mean": sum(r["n_output_tokens"] for r in rows) / len(rows),
                   "prompt_total": sum(r["n_prompt_tokens"] for r in rows),
                   "output_total": sum(r["n_output_tokens"] for r in rows)},
        "latency": {"batch_generation_wall_s": meta.get("generation_wall_s"),
                    "batch_s_per_request": (meta["generation_wall_s"] / meta["n"]) if meta.get("n") else None,
                    "output_tokens_per_s": meta.get("output_tokens_per_s"), "sequential": meta.get("latency_s")},
        "error_categories": ov["error_categories"],
        "per_category": {c: {"n": d["n"], "official_accuracy":
                             sum(r["official_valid"] for r in rows if r["category"] == c) / d["n"]}
                         for c, d in agg["per_category"].items()},
    }
    m["official_macro_accuracy"] = sum(d["official_accuracy"] for d in m["per_category"].values()) / len(m["per_category"])
    return m


def group_of(r):
    if r["official_valid"]:
        return None
    return GROUP_OF.get(r["error_category"], "other")


def transitions(ref: list[dict], new: list[dict]):
    a = {r["sample_id"]: r for r in ref}
    b = {r["sample_id"]: r for r in new}
    ids = sorted(set(a) & set(b))
    overall = collections.Counter()
    by_group = collections.defaultdict(collections.Counter)
    for i in ids:
        x, y = a[i], b[i]
        key = ("C" if x["official_valid"] else "I") + "->" + ("C" if y["official_valid"] else "I")
        overall[key] += 1
        gx, gy = group_of(x), group_of(y)
        if gx:   # ref error of this type: fixed, same error, other error
            by_group[gx]["ref_errors"] += 1
            by_group[gx]["fixed (I->C)"] += y["official_valid"]
            by_group[gx]["persisted same type (I->I)"] += (gy == gx)
            by_group[gx]["changed type (I->I)"] += (not y["official_valid"] and gy != gx)
        if gy:
            by_group[gy]["new_errors"] += 1
            by_group[gy]["introduced (C->I)"] += x["official_valid"]
    # Decision vs execution: (1) was the invoke/no-invoke decision right, before -> after;
    # (2) on tool-required samples where BOTH models invoked, did correctness change? (2) isolates
    # tool-selection/argument quality from any shift in the tendency to call.
    decision = collections.Counter()
    for i in ids:
        x, y = a[i], b[i]
        need = x["needs_call"]
        dx, dy = (x["n_calls"] > 0) == need, (y["n_calls"] > 0) == need
        decision[("tool_required" if need else "no_tool") + " decision " + ("R" if dx else "W") + "->" + ("R" if dy else "W")] += 1
    both = [i for i in ids if a[i]["needs_call"] and a[i]["n_calls"] > 0 and b[i]["n_calls"] > 0]
    n01 = sum((not a[i]["official_valid"]) and b[i]["official_valid"] for i in both)
    n10 = sum(a[i]["official_valid"] and not b[i]["official_valid"] for i in both)
    execution = {"n_both_invoked_tool_required": len(both),
                 "ref_accuracy": sum(a[i]["official_valid"] for i in both) / len(both) if both else None,
                 "new_accuracy": sum(b[i]["official_valid"] for i in both) / len(both) if both else None,
                 "fixed": n01, "broken": n10, "mcnemar_exact_p": mcnemar_exact(n01, n10)}
    return {"n_paired": len(ids), "overall": dict(overall), "by_group": {g: dict(c) for g, c in by_group.items()},
            "decision": dict(sorted(decision.items())), "execution_given_both_invoked": execution}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=path.jsonl (first = reference)")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--transitions", default=None)
    args = ap.parse_args()
    samples = {s["sample_id"]: s for s in load_bfcl()[0]}
    splits = json.loads((ROOT / "data/splits/bfcl_v4_p1_splits.json").read_text())
    rnd = random.Random(SEED)
    runs = [tuple(x.split("=", 1)) for x in args.runs]
    scored, res = {}, {"split": args.split, "split_hash": splits["split_hash"], "reference": runs[0][0],
                       "runs": {}, "paired_vs_reference": {}, "transitions_vs_reference": {}}
    for name, p in runs:
        rows, meta = score_run(ROOT / p, samples, args.split)
        ids = {r["sample_id"] for r in rows}
        expect = set(splits["splits"][args.split])
        assert ids == expect, f"{name}: {len(ids)} rows vs {len(expect)} in frozen {args.split} split"
        scored[name] = rows
        res["runs"][name] = {"file": p, "model": meta.get("model"), "weights_sha256": meta.get("weights_sha256"),
                             **metrics(rows, meta, rnd)}
    ref_name = runs[0][0]
    ref = {r["sample_id"]: r for r in scored[ref_name]}
    for name, _ in runs[1:]:
        new = {r["sample_id"]: r for r in scored[name]}
        ids = sorted(ref)
        a = [float(ref[i]["official_valid"]) for i in ids]
        b = [float(new[i]["official_valid"]) for i in ids]
        n01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
        n10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
        sub = {}
        for lab, keep in (("tool_required", lambda r: r["needs_call"]), ("no_tool", lambda r: not r["needs_call"])):
            ii = [i for i in ids if keep(ref[i])]
            sub[lab] = {"n": len(ii), "delta": (sum(new[i]["official_valid"] for i in ii) - sum(ref[i]["official_valid"] for i in ii)) / len(ii)}
        res["paired_vs_reference"][name] = {
            "accuracy_delta": (sum(b) - sum(a)) / len(a), "delta_ci95_paired_bootstrap": paired_boot_diff(a, b, rnd),
            "discordant_ref_wrong_new_right": n01, "discordant_ref_right_new_wrong": n10,
            "mcnemar_exact_p": mcnemar_exact(n01, n10), "by_need": sub}
        res["transitions_vs_reference"][name] = transitions(scored[ref_name], scored[name])
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    if args.transitions:
        with open(args.transitions, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "reference", "experiment", "group", "measure", "count"])
            for name, t in res["transitions_vs_reference"].items():
                for k, v in t["overall"].items():
                    w.writerow([args.split, ref_name, name, "ALL", k, v])
                for g in list(GROUPS) + ["other"]:
                    for k, v in t["by_group"].get(g, {}).items():
                        w.writerow([args.split, ref_name, name, g, k, v])
                for k, v in t["decision"].items():
                    w.writerow([args.split, ref_name, name, "invoke_decision", k, v])
                ex = t["execution_given_both_invoked"]
                for k in ("n_both_invoked_tool_required", "fixed", "broken"):
                    w.writerow([args.split, ref_name, name, "execution_given_both_invoked", k, ex[k]])
    for name, m in res["runs"].items():
        inv = m["invocation"]
        print(f"{name:6s} acc {m['official_accuracy']:.4f} {m['official_accuracy_ci95']} req {m['tool_required_accuracy']:.3f} "
              f"notool {m['no_tool_accuracy']:.3f} sel {m['tool_selection_accuracy']:.3f} arg {m['argument_value_accuracy']:.3f} "
              f"json {m['json_validity']:.3f} P/R {inv['precision']:.3f}/{inv['recall']:.3f} trunc {m['truncation_rate']:.3f}")
    for name, p in res["paired_vs_reference"].items():
        print(f"{name} vs {ref_name}: d={p['accuracy_delta']:+.4f} {p['delta_ci95_paired_bootstrap']} "
              f"+{p['discordant_ref_wrong_new_right']}/-{p['discordant_ref_right_new_wrong']} p={p['mcnemar_exact_p']:.3g} "
              f"req {p['by_need']['tool_required']['delta']:+.3f} notool {p['by_need']['no_tool']['delta']:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
