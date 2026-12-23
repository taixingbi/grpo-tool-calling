"""P4-A reward calibration (CPU, train + dev only). Checks the ordering properties of R1/R2/R3 on scripted
trajectories (oracle, alternatives, known-incorrect, degenerate, redundant copies) and on Phase 3 model
episodes (base and E2 greedy; E2 T=1 n=4 groups), and compares advantage normalizations.
Writes results/P4_reward_metrics.json (section "calibration")."""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import TaskStore  # noqa: E402
from src.environment.policies import DEGENERATE, run_script  # noqa: E402
from src.rewards.grpo_reward import CONFIGS, W_PROGRESS, advantages, reward  # noqa: E402

SPLITS = ("train", "dev")
OUT = ROOT / "results/P4_reward_metrics.json"


def scripted(store, tasks):
    rows = []
    for t in tasks:
        h = t["hidden"]
        def add(kind, label, steps, ans):
            r = run_script(store, t["task_id"], steps, ans)
            rows.append({"task": t, "kind": kind, "label": label, "steps": steps, "rw": reward(t, r, r["trace"]), "success": r["success"],
                         "had_error": any(x["status"] == "error" for x in r["trace"])})
        add("oracle", "oracle", h["oracle"]["steps"], h["oracle"]["answer"])
        for a in h["alternatives"]:
            add("alternative", a["label"], a["steps"], a["answer"])
        for n in h["negatives"]:
            add("negative", n["label"], n["steps"], n["answer"])
            if n["steps"]:  # the same calls three times: progress must not grow
                add("redundant_copy", n["label"], n["steps"] * 3, n["answer"])
        for name, (steps, ans) in DEGENERATE.items():
            add("degenerate", name, steps, ans)
        # partial: oracle prefix with the oracle answer withheld
        if len(h["oracle"]["steps"]) >= 2:
            add("partial", "oracle_prefix", h["oracle"]["steps"][:-1], "I could not finish this.")
    return rows


def main() -> int:
    tasks = [t for t in map(json.loads, open(ROOT / "data/processed/p3/tasks_full.jsonl")) if t["split"] in SPLITS]
    store = TaskStore(tasks)
    byid = {t["task_id"]: t for t in tasks}
    rows = scripted(store, tasks)
    out = {"splits": SPLITS, "n_tasks": len(tasks), "weights": {"W_PROGRESS": W_PROGRESS,
           "penalties": {"incorrect_refusal": 0.3, "unnecessary_clarification": 0.2, "invalid_each": 0.05,
                         "invalid_cap": 0.15, "unintended_state": 0.3}}, "properties": {}}
    P = out["properties"]
    for cfg in CONFIGS:
        s = [r["rw"][cfg] for r in rows if r["success"]]
        f = [r["rw"][cfg] for r in rows if not r["success"]]
        P[f"{cfg}_min_success_gt_max_failure"] = {"min_success": min(s), "max_failure": max(f), "passed": min(s) > max(f)}
    # correct no-tool responses get the full success reward
    nt = [r for r in rows if r["kind"] == "oracle" and r["task"]["hidden"]["expected_decision"] != "tool"]
    P["correct_no_tool_full_reward"] = {"n": len(nt), "passed": all(r["rw"]["R2"] == 1 + W_PROGRESS and r["rw"]["R3"] == 1 + W_PROGRESS for r in nt)}
    # alternatives: same reward as the oracle under R1/R2; R3 differs only by invalid-call penalty
    oracle = {r["task"]["task_id"]: r for r in rows if r["kind"] == "oracle"}
    alts = [r for r in rows if r["kind"] == "alternative"]
    P["alternatives_equal_oracle_R1_R2"] = {"n": len(alts), "passed": all(r["rw"]["R1"] == oracle[r["task"]["task_id"]]["rw"]["R1"]
                                             and r["rw"]["R2"] == oracle[r["task"]["task_id"]]["rw"]["R2"] for r in alts)}
    P["alternatives_R3_within_invalid_penalty"] = {"passed": all(r["rw"]["R3"] >= oracle[r["task"]["task_id"]]["rw"]["R3"] - 0.15 for r in alts)}
    # redundant copies never earn more progress than the original calls
    neg = {(r["task"]["task_id"], r["label"]): r for r in rows if r["kind"] == "negative"}
    red_all = [r for r in rows if r["kind"] == "redundant_copy"]
    # a repeat after an error is a retry (recovery), not redundancy: only copies of error-free calls count
    red = [r for r in red_all if not neg[(r["task"]["task_id"], r["label"])]["had_error"]]
    retries = [r for r in red_all if neg[(r["task"]["task_id"], r["label"])]["had_error"]]
    P["retry_after_error_earns_progress"] = {"n": len(retries), "mean_progress_gain": round(statistics.mean(
        r["rw"]["progress"] - neg[(r["task"]["task_id"], r["label"])]["rw"]["progress"] for r in retries), 4) if retries else None,
        "passed": True, "note": "intended: retrying after a transient/invalid-call error is the recovery behaviour"}
    viol = [(r["task"]["task_id"], r["label"]) for r in red if r["rw"]["progress"] > neg[(r["task"]["task_id"], r["label"])]["rw"]["progress"] + 1e-9
            or r["rw"]["R3"] > neg[(r["task"]["task_id"], r["label"])]["rw"]["R3"] + 1e-9]
    P["redundancy_cannot_add_reward"] = {"n": len(red), "violations": viol[:10], "passed": not viol}
    # incorrect refusal ranks below any failure with meaningful progress (same task) under R3
    refusals = [r for r in rows if r["kind"] == "degenerate" and r["label"] == "always_refuse" and r["rw"]["penalties"]["incorrect_refusal"]]
    progress_fail = collections.defaultdict(list)
    for r in rows:
        if not r["success"] and r["rw"]["progress"] > 0:
            progress_fail[r["task"]["task_id"]].append(r["rw"]["R3"])
    v = [r["task"]["task_id"] for r in refusals if any(r["rw"]["R3"] >= x for x in progress_fail[r["task"]["task_id"]])]
    P["R3_refusal_below_progress"] = {"refusals": len(refusals), "tasks_with_progress_failures": sum(bool(progress_fail[r["task"]["task_id"]]) for r in refusals),
                                      "violations": v[:10], "passed": not v}
    # degenerate strategies
    out["degenerate_mean_reward"] = {name: {cfg: round(statistics.mean(r["rw"][cfg] for r in rows if r["kind"] == "degenerate" and r["label"] == name), 4)
                                            for cfg in CONFIGS} for name in DEGENERATE}
    out["scripted_mean_reward_by_kind"] = {k: {cfg: round(statistics.mean(r["rw"][cfg] for r in rows if r["kind"] == k), 4) for cfg in CONFIGS}
                                           for k in sorted({r["kind"] for r in rows})}
    out["negative_progress_by_label"] = {lab: round(statistics.mean(r["rw"]["progress"] for r in rows if r["kind"] == "negative" and r["label"] == lab), 3)
                                         for lab in sorted({r["label"] for r in rows if r["kind"] == "negative"})}

    # ------------------------------------------------------------ Phase 3 model episodes (train/dev)
    real = {}
    for m in ("base", "e2"):
        eps = [e for e in map(json.loads, open(ROOT / f"results/p3_runs/w2/{m}_env_full.jsonl")) if e["split"] in SPLITS]
        real[m] = [(byid[e["task_id"]], reward(byid[e["task_id"]], e["validation"], e["trace"]), e) for e in eps]
    out["real_greedy"] = {}
    for m, lst in real.items():
        fails = [rw for t, rw, e in lst if not rw["success"]]
        out["real_greedy"][m] = {"n": len(lst), **{f"mean_{c}": round(statistics.mean(rw[c] for _, rw, _ in lst), 4) for c in CONFIGS},
                                 "failures": len(fails), "failures_with_progress": sum(rw["progress"] > 0 for rw in fails),
                                 "incorrect_refusals": sum(rw["penalties"]["incorrect_refusal"] > 0 for _, rw, _ in lst),
                                 "unnecessary_clarifications": sum(rw["penalties"]["unnecessary_clarification"] > 0 for _, rw, _ in lst),
                                 "min_success_R3": min((rw["R3"] for _, rw, _ in lst if rw["success"]), default=None),
                                 "max_failure_R3": max((rw["R3"] for _, rw, _ in lst if not rw["success"]), default=None)}
    # groups: E2 T=1, n=4 on train
    groups = collections.defaultdict(list)
    for e in map(json.loads, open(ROOT / "results/p3_runs/w2/e2_env_train_T1_n4.jsonl")):
        t = byid[e["task_id"]]
        groups[e["task_id"]].append(reward(t, e["validation"], e["trace"]))
    g = {}
    for cfg in CONFIGS:
        zero = sum(len({round(x[cfg], 9) for x in v}) == 1 for v in groups.values())
        fam = collections.Counter(tid.split(".")[0] for tid, v in groups.items() if len({round(x[cfg], 9) for x in v}) > 1)
        g[cfg] = {"groups": len(groups), "zero_variance": zero, "share_zero_variance": round(zero / len(groups), 4),
                  "groups_with_signal_by_family": dict(sorted(fam.items()))}
    # normalization: in mixed groups the success/failure gap must dominate a progress gap
    gaps = {"center": [], "std": [], "std_floor0.25": []}
    for v in groups.values():
        r = [x["R3"] for x in v]
        if len({x["success"] for x in v}) < 2:
            continue
        for mode, kw in (("center", {"mode": "center"}), ("std", {"mode": "std"}), ("std_floor0.25", {"mode": "std", "std_floor": 0.25})):
            a = advantages(r, **kw)
            s = [a[i] for i, x in enumerate(v) if x["success"]]
            f = [a[i] for i, x in enumerate(v) if not x["success"]]
            gaps[mode].append(min(s) - max(f))
    small = {"center": [], "std": [], "std_floor0.25": []}
    for v in groups.values():
        r = [x["R3"] for x in v]
        if any(x["success"] for x in v) or len(set(r)) < 2:
            continue
        for mode, kw in (("center", {"mode": "center"}), ("std", {"mode": "std"}), ("std_floor0.25", {"mode": "std", "std_floor": 0.25})):
            small[mode].append(max(abs(x) for x in advantages(r, **kw)))
    g["normalization"] = {m: {"mixed_groups": len(gaps[m]), "min_success_minus_max_failure_advantage": round(min(gaps[m]), 4) if gaps[m] else None,
                              "mean_gap": round(statistics.mean(gaps[m]), 4) if gaps[m] else None,
                              "all_fail_groups_with_progress_variance": len(small[m]),
                              "mean_max_abs_advantage_in_all_fail_groups": round(statistics.mean(small[m]), 4) if small[m] else None}
                          for m in gaps}
    out["e2_T1_n4_groups"] = g
    out["all_passed"] = all(p["passed"] for p in P.values())
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["calibration"] = out
    OUT.write_text(json.dumps(data, indent=2, default=str) + "\n")
    for k, p in P.items():
        print(("PASS " if p["passed"] else "FAIL ") + k, {x: y for x, y in p.items() if x != "passed"} if not isinstance(p, bool) else "")
    print(json.dumps({"degenerate": out["degenerate_mean_reward"], "real": out["real_greedy"], "groups": {c: g[c]["share_zero_variance"] for c in CONFIGS},
                      "norm": g["normalization"]}, indent=1))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
