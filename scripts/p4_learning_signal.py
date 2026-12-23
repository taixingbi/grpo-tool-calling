"""P4-B learning-signal analysis (CPU) on sampled train rollouts (T=1.0, n=8; G=4 = samples 0-3).
Writes results/P4_reward_metrics.json section "learning_signal"."""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rewards.grpo_reward import CONFIGS, reward  # noqa: E402

TARGET = ("C1_search_then_get", "C2_retrieve_then_calculate", "G1_transient_retry", "G6_timeout_retry")


def analyse(rows, tasks, G):
    groups = collections.defaultdict(list)
    for e in rows:
        if e["sample"] < G:
            t = tasks[e["task_id"]]
            groups[e["task_id"]].append((reward(t, e["validation"], e["trace"]), e))
    out = {"G": G, "groups": len(groups)}
    for cfg in CONFIGS:
        var = [statistics.pvariance([r[cfg] for r, _ in v]) for v in groups.values()]
        zero = sum(x < 1e-12 for x in var)
        fam = collections.defaultdict(lambda: [0, 0])
        for tid, v in groups.items():
            f = fam[tid.split(".")[0]]
            f[0] += 1
            f[1] += statistics.pvariance([r[cfg] for r, _ in v]) > 1e-12
        out[cfg] = {"mean_within_group_variance": round(statistics.mean(var), 5), "zero_variance_groups": zero,
                    "share_zero_variance": round(zero / len(groups), 4),
                    "signal_share_by_family": {k: round(b / a, 3) for k, (a, b) in sorted(fam.items())}}
    eps = [(r, e) for v in groups.values() for r, e in v]
    out["success_rate"] = round(statistics.mean(r["success"] for r, _ in eps), 4)
    out["groups_with_any_success"] = sum(any(r["success"] for r, _ in v) for v in groups.values())
    out["partial_progress_rate_among_failures"] = round(statistics.mean(r["progress"] > 0 for r, _ in eps if not r["success"]), 4)
    out["incorrect_refusal_rate"] = round(statistics.mean(r["penalties"]["incorrect_refusal"] > 0 for r, _ in eps), 4)
    ms = [(r, e) for r, e in eps if tasks[e["task_id"]]["hidden"]["multi_step"]]
    out["multi_step_completion_rate"] = round(statistics.mean(r["success"] for r, _ in ms), 4)
    out["target_families"] = {}
    for f in TARGET:
        fe = [(r, e) for r, e in eps if e["task_id"].startswith(f)]
        fg = [v for tid, v in groups.items() if tid.startswith(f)]
        out["target_families"][f] = {
            "episodes": len(fe), "successes": sum(r["success"] for r, _ in fe),
            "groups_with_success": sum(any(r["success"] for r, _ in v) for v in fg),
            "mean_progress": round(statistics.mean(r["progress"] for r, _ in fe), 4),
            "mean_tool_calls": round(statistics.mean(len(e["trace"]) for _, e in fe), 3),
            "refusals": sum(r["penalties"]["incorrect_refusal"] > 0 for r, _ in fe),
            "retried_after_error": sum(any(s["status"] == "error" for s in e["trace"][:-1]) and len(e["trace"]) > 1 for _, e in fe),
            "chained": sum(r["items"].get("chaining", False) for r, _ in fe),
            "R3_signal_groups": sum(statistics.pvariance([r["R3"] for r, _ in v]) > 1e-12 for v in fg),
            "R2_signal_groups": sum(statistics.pvariance([r["R2"] for r, _ in v]) > 1e-12 for v in fg)}
    return out


def main():
    tasks = {t["task_id"]: t for t in map(json.loads, open(ROOT / "data/processed/p3/tasks_full.jsonl"))}
    res = {}
    for m in ("base", "e2"):
        rows = [json.loads(l) for l in open(ROOT / f"results/p4_runs/w1/{m}_train_T1_n8.jsonl")]
        assert all(tasks[r["task_id"]]["split"] == "train" for r in rows)
        res[m] = {f"G{G}": analyse(rows, tasks, G) for G in (4, 8)}
    p = ROOT / "results/P4_reward_metrics.json"
    d = json.loads(p.read_text())
    d["learning_signal"] = res
    p.write_text(json.dumps(d, indent=2) + "\n")
    for m in res:
        for G in ("G4", "G8"):
            a = res[m][G]
            print(m, G, "succ", a["success_rate"], "anysucc", a["groups_with_any_success"], {c: a[c]["share_zero_variance"] for c in CONFIGS},
                  "refusal", a["incorrect_refusal_rate"], "multi", a["multi_step_completion_rate"], "partial", a["partial_progress_rate_among_failures"])
            for f, v in a["target_families"].items():
                print("    ", f, v)


if __name__ == "__main__":
    main()
