"""Paper 1: aggregate routing results -> results/P1_routing_comparison.json (aggregates only).

  python paper1-tool-routing/scripts/p1_compare.py
Reads per-item predictions from results/paper1_runs/{cpu,w1,shared7b}/*.jsonl (gitignored). For every method:
joint accuracy (Wilson CI) + secondary metrics + outcome counts, per split x track (+ scale K), seen vs unseen,
robustness variants (paired deltas vs the default rendering), retrieval filtering (candidate recall + accuracy),
latency / tokens / throughput. Paired comparisons (bootstrap CI, McNemar) against BM25 on the same confirm items.
"""
from __future__ import annotations

import collections
import glob
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.core import OUTCOMES, wilson  # noqa: E402
from scripts.p2_evaluate import mcnemar_exact  # noqa: E402

RUNS = ROOT / "results/paper1_runs"
CORRECT = {"correct_tool", "correct_no_call"}


def summary(rows):
    oc = collections.Counter(r["outcome"] for r in rows)
    n = len(rows)
    nt = sum(r["label"] == "tool" for r in rows)
    nn = n - nt
    k = oc["correct_tool"] + oc["correct_no_call"]
    called = oc["correct_tool"] + oc["wrong_tool"] + oc["unnecessary_call"]
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"n": n, "joint_accuracy": r(k, n), "ci95": wilson(k, n), "no_call_accuracy": r(oc["correct_no_call"], nn),
            "tool_selection_accuracy": r(oc["correct_tool"], nt), "tool_call_precision": r(oc["correct_tool"], called),
            "tool_call_recall": r(oc["correct_tool"] + oc["wrong_tool"], nt), "false_positive_call_rate": r(oc["unnecessary_call"], nn),
            "false_negative_call_rate": r(oc["missed_call"], nt), "wrong_tool_rate": r(oc["wrong_tool"], nt),
            "invalid_output_rate": r(oc["invalid_output"], n), "skipped": oc.get("skipped", 0),
            "outcomes": {o: oc.get(o, 0) for o in OUTCOMES}}


def paired(a, b, B=5000, seed=0):
    ids = sorted(set(a) & set(b))
    d = [int(b[i]) - int(a[i]) for i in ids]
    rnd = random.Random(seed)
    bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(B))
    fixed = sum(1 for i in ids if not a[i] and b[i])
    broken = sum(1 for i in ids if a[i] and not b[i])
    return {"n": len(ids), "delta_pp": round(100 * sum(d) / len(d), 2), "ci95_pp": [round(100 * bs[int(.025 * B)], 2), round(100 * bs[int(.975 * B) - 1], 2)],
            "mcnemar_p": mcnemar_exact(fixed, broken)}


def load_runs():
    out = {}
    for f in sorted(glob.glob(str(RUNS / "cpu/*.jsonl"))):
        out[f"cpu:{Path(f).stem}"] = [json.loads(l) for l in open(f)]
    for d in ("w1b", "shared7b"):
        for f in sorted(glob.glob(str(RUNS / d / "*.jsonl"))):
            out[f"{d}:{Path(f).stem}"] = [json.loads(l) for l in open(f)]
    return out


def main() -> int:
    runs = load_runs()
    out = {"methods": {}, "robustness": {}, "retrieval": {}, "latency": {}, "paired_vs_bm25": {}, "scale": {}, "notes": []}
    bench = {}
    for s in ("dev", "confirm"):
        for l in open(ROOT / f"data/processed/paper1/bench/{s}.jsonl"):
            ex = json.loads(l)
            bench[ex["id"]] = ex
    for name, rows in runs.items():
        if name.endswith("_robust") or name.endswith("_retrieval") or name.endswith("_latency"):
            continue
        res = {}
        for s in ("dev", "confirm"):
            R = [r for r in rows if r["split"] == s and r.get("variant", "default") == "default"]
            if not R:
                continue
            res[s] = {"all": summary(R)}
            for t in sorted({r["track"] for r in R}):
                res[s][t] = summary([r for r in R if r["track"] == t])
            fam = collections.defaultdict(list)
            for r in R:
                if r["track"] == "unseen_family":
                    fam[bench[r["id"]]["provenance"].get("family_group", "?")].append(r)
            res[s]["unseen_family_by_source"] = {k: summary(v) for k, v in sorted(fam.items())}
            res[s]["scale_by_k"] = {k: summary([r for r in R if r["track"] == "scale" and r["k"] == k]) for k in (5, 10, 20, 50, 100)}
            res[s]["excluding_scale"] = summary([r for r in R if r["track"] != "scale"])
            meta = {}
            if rows and "n_prompt" in rows[0]:
                meta = {"mean_prompt_tokens": round(statistics.mean(r["n_prompt"] for r in R), 1),
                        "mean_output_tokens": round(statistics.mean(r["n_out"] for r in R), 2)}
            res[s]["tokens"] = meta
        out["methods"][name] = res
    # paired comparisons vs BM25 on confirm (excluding scale, so each request counts once) and per track
    ref = {r["id"]: r["outcome"] in CORRECT for r in runs.get("cpu:bm25", []) if r["split"] == "confirm" and r["track"] != "scale"}
    for name, rows in runs.items():
        if name == "cpu:bm25" or name.endswith(("_robust", "_retrieval", "_latency")):
            continue
        cur = {r["id"]: r["outcome"] in CORRECT for r in rows if r["split"] == "confirm" and r["track"] != "scale" and r.get("variant", "default") == "default"}
        if cur and ref:
            out["paired_vs_bm25"][name] = paired(ref, cur)
    # robustness: paired deltas of each variant vs the default rendering of the same item
    for name, rows in runs.items():
        if not name.endswith("_robust"):
            continue
        by = collections.defaultdict(dict)
        for r in rows:
            base_id = r["id"].split("::")[0]
            by[r["variant"]][base_id] = r["outcome"] in CORRECT
        res = {"default": {"n": len(by["default"]), "joint_accuracy": round(sum(by["default"].values()) / max(1, len(by["default"])), 4)}}
        for v, d in by.items():
            if v == "default":
                continue
            res[v] = {"joint_accuracy": round(sum(d.values()) / max(1, len(d)), 4), "paired_vs_default": paired(by["default"], d),
                      "outcomes": dict(collections.Counter(r["outcome"] for r in rows if r["variant"] == v))}
        out["robustness"][name] = res
    for name, rows in runs.items():
        if not name.endswith("_retrieval"):
            continue
        res = {}
        for v in sorted({r["variant"] for r in rows}):
            R = [r for r in rows if r["variant"] == v]
            tool = [r for r in R if r["label"] == "tool"]
            res[v] = {"n": len(R), "candidate_recall_tool_items": round(sum(r["retrieval_recall"] for r in tool) / max(1, len(tool)), 4),
                      **summary(R)}
        out["retrieval"][name] = res
    for name, rows in runs.items():
        if not name.endswith("_latency"):
            continue
        lat = sorted(r["latency_s"] for r in rows)
        out["latency"][name] = {"n": len(lat), "p50_s": round(lat[len(lat) // 2], 4), "p95_s": round(lat[int(.95 * len(lat)) - 1], 4),
                                "mean_prompt_tokens": round(statistics.mean(r["n_prompt"] for r in rows), 1),
                                "mean_output_tokens": round(statistics.mean(r["n_out"] for r in rows), 2)}
    for f in glob.glob(str(RUNS / "*/*.meta.json")):
        m = json.loads(open(f).read())
        out["latency"].setdefault("_run_meta", {})[Path(f).name.replace(".jsonl.meta.json", "").replace(".meta.json", "")] = m
    (ROOT / "results/P1_routing_comparison.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"{'method':32s} {'dev':>7s} {'conf':>7s} {'seen':>6s} {'unseen':>6s} {'family':>6s} {'hard':>6s} {'k5':>6s} {'k100':>6s} {'noCall':>6s} {'wrong':>6s} {'inval':>6s}")
    for name, res in out["methods"].items():
        c = res.get("confirm", {})
        g = lambda t, k="joint_accuracy": (c.get(t) or {}).get(k)  # noqa: E731
        print(f"{name:32s} {str((res.get('dev') or {}).get('all', {}).get('joint_accuracy')):>7s} {str(g('excluding_scale')):>7s} {str(g('seen')):>6s} {str(g('unseen_tool')):>6s} "
              f"{str(g('unseen_family')):>6s} {str(g('hard')):>6s} {str(c.get('scale_by_k', {}).get(5, {}).get('joint_accuracy')):>6s} "
              f"{str(c.get('scale_by_k', {}).get(100, {}).get('joint_accuracy')):>6s} {str(g('excluding_scale', 'no_call_accuracy')):>6s} "
              f"{str(g('excluding_scale', 'wrong_tool_rate')):>6s} {str(g('excluding_scale', 'invalid_output_rate')):>6s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
