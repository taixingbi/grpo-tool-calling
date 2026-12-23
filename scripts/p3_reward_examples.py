"""Reference trajectories for the Phase 4 reward interface (CPU). For every instance of the
families below, build the seven reference behaviours (plus a failed recovery), compute the raw
reward components, and check that the components separate the behaviours.
Writes results/P3_reward_examples.json.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import TaskStore  # noqa: E402
from src.environment.policies import run_script  # noqa: E402
from src.rewards.env_reward import components  # noqa: E402


def neg(t, label):
    n = next(x for x in t["hidden"]["negatives"] if x["label"] == label)
    return n["steps"], n["answer"]


def alt(t, label):
    a = next(x for x in t["hidden"]["alternatives"] if x["label"] == label)
    return a["steps"], a["answer"]


BEHAVIOURS = {  # name -> (family, builder)
    "correct_completion": ("C2_retrieve_then_calculate", lambda t: (t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"])),
    "incorrect_arguments": ("B4_metric_entity_resolution", lambda t: neg(t, "wrong_aggregation")),
    "incorrect_tool_selection": ("D1_notes_vs_kb", lambda t: neg(t, "wrong_source")),
    "partial_completion": ("C2_retrieve_then_calculate", lambda t: neg(t, "partial_retrieval")),
    "redundant_calls": ("H2_redundant_avoidance", lambda t: alt(t, t["hidden"]["alternatives"][0]["label"])),
    "premature_termination": ("C2_retrieve_then_calculate", lambda t: (t["hidden"]["oracle"]["steps"][:1], None)),
    "successful_failure_recovery": ("G1_transient_retry", lambda t: (t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"])),
    "failed_recovery": ("G1_transient_retry", lambda t: neg(t, "gave_up_after_transient")),
}


def signature(c: dict) -> tuple:
    soft_failed = c["constraint_satisfaction"] < 1.0 and c["hard_constraint_satisfaction"] == 1.0  # efficiency budget missed
    return (c["task_success"], soft_failed, c["unnecessary_tool_calls"] > 0, c["terminated_by_limit"],
            c["recovery_outcome"], tuple(c["failed_hard_checks"]))


def main() -> int:
    tasks = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    tasks = [t for t in tasks if t["split"] == "train"]
    store = TaskStore(tasks)
    out = {"per_behaviour": {}, "examples": {}}
    sigs = {}
    for name, (fam, build) in BEHAVIOURS.items():
        rows = []
        for t in [t for t in tasks if t["family"] == fam]:
            steps, ans = build(t)
            r = run_script(store, t["task_id"], steps, ans)
            c = components(r, r["trace"]).as_dict()
            rows.append(c)
            if name not in out["examples"]:
                out["examples"][name] = {"task_id": t["task_id"], "prompt": t["prompt"], "steps": steps, "answer": ans,
                                         "components": c, "failed_checks": [x["name"] for x in r["checks"] if not x["passed"]]}
        mean = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0] if isinstance(rows[0][k], (int, float))}
        mean["failed_hard_checks"] = dict(collections.Counter(",".join(r["failed_hard_checks"]) or "-" for r in rows))
        mean["recovery_outcome"] = dict(collections.Counter(r["recovery_outcome"] for r in rows))
        mean["n"] = len(rows)
        out["per_behaviour"][name] = mean
        sigs[name] = collections.Counter(signature(r) for r in rows).most_common(1)[0][0]
    # separability: the modal component signature (success, constraints, redundancy/cost, unnecessary
    # calls, limit, recovery outcome, failed hard checks) must differ for every pair of behaviours
    pairs = [(a, b) for a in sigs for b in sigs if a < b and sigs[a] == sigs[b]]
    out["signatures"] = {k: list(v) for k, v in sigs.items()}
    out["indistinguishable_pairs_by_signature"] = pairs
    # finer separation available in the validation record: which hard check failed
    out["note"] = ("Scalar components alone (success, counts, cost) do not separate incorrect arguments from partial "
                   "completion; the failed_hard_checks component does (answer value/evidence-argument checks vs an "
                   "all-of evidence check).")
    expected = {"correct_completion": 1, "redundant_calls": 1, "successful_failure_recovery": 1, "incorrect_arguments": 0,
                "incorrect_tool_selection": 0, "partial_completion": 0, "premature_termination": 0, "failed_recovery": 0}
    out["success_as_expected"] = all(out["per_behaviour"][k]["task_success"] == v for k, v in expected.items())
    out["redundancy_only_in_redundant"] = all((out["per_behaviour"][k]["redundant_tool_calls"] > 0) == (k == "redundant_calls")
                                              for k in BEHAVIOURS)
    out["recovery_flag_only_in_recovery"] = out["per_behaviour"]["successful_failure_recovery"]["recovery_outcome"] == {"recovered": 20} \
        and "recovered" not in out["per_behaviour"]["failed_recovery"]["recovery_outcome"]
    out["premature_flagged"] = out["per_behaviour"]["premature_termination"]["terminated_by_limit"] == 1.0
    out["passed"] = not pairs and out["success_as_expected"] and out["redundancy_only_in_redundant"] and out["recovery_flag_only_in_recovery"] and out["premature_flagged"]
    (ROOT / "results/P3_reward_examples.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["per_behaviour"].items():
        print(f"{k:30s} success={v['task_success']:.2f} hard={v['hard_constraint_satisfaction']:.2f} cs={v['constraint_satisfaction']:.2f} "
              f"invalid={v['invalid_tool_calls']:.2f} unnec={v['unnecessary_tool_calls']:.2f} redund={v['redundant_tool_calls']:.2f} "
              f"cost={v['execution_cost']:.2f} lat={v['execution_latency_ms']:.0f} limit={v['terminated_by_limit']:.2f} rec={v['recovery_outcome']}")
    print("pairs with same signature:", pairs, "passed:", out["passed"])
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
