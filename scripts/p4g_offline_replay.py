"""Phase 4-G P4G-E: offline replay screening of the deterministic guard (C1) on recorded traces (CPU).

  python scripts/p4g_offline_replay.py
For every recorded episode (P4-F final window, 7 models x 2 prompt formats x 402 confirm tasks) the guard is
applied to each recorded call in order, with the observable state rebuilt from the recording. A would-be block
is labelled from the recording itself:
  justified   - the blocked call, as recorded, brought nothing new: an identical repeat whose recorded result
                equals the earlier one, or a repeat of a non-retryable error that failed again, or a call that the
                environment rejected anyway (unknown tool / missing argument), or a call on the last turn (which
                always ends in max_turns)
  unjustified - the recorded call returned new information or succeeded (a legitimate call would be blocked)
Only the FIRST intervention per episode is a real divergence point: after it the trajectory would change, so
later would-be blocks are reported separately and nothing here is a counterfactual success.
Also: the guard on every reference (oracle + alternative) trajectory of P3 full, P4-F confirm, P4-G dev/confirm
-> legitimate-call false positives, including polling and transient retries.
Output: results/P4G_offline_replay.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p4g_root_cause import classify, state_after, turn_steps  # noqa: E402
from src.controller.sufficiency import ObsState, canon, guard_call  # noqa: E402
from src.environment.env import EnvConfig, TaskStore, ToolEnv  # noqa: E402
from src.environment.tools import ALL_TOOLS, TOOL_NAMES  # noqa: E402

CFG = EnvConfig()


def obs_of(step):
    return {"error": step["error"]} if step["status"] == "error" else step["result"]


def replay_episode(task, ep):
    tools = [ALL_TOOLS[n].definition() for n in (task.get("tools") or TOOL_NAMES)]
    st = ObsState.new(task["prompt"], tools, CFG.max_tool_calls, CFG.max_turns)
    events = []
    per_turn = turn_steps(ep)
    for k, steps in enumerate(per_turn):
        st.turn = k
        for s in steps:
            if s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED":
                continue
            if s["tool"] == "<malformed>":
                st.add("<malformed>", None, obs_of(s))
                st.calls_used += 1
                continue
            v = guard_call(st, s["tool"], s["arguments"])
            if v is None and k == CFG.max_turns - 1:
                v = ("final_turn", "")
            if v:
                rule = v[0]
                prev = [h for h in st.history if h.tool == s["tool"] and canon(h.args) == canon(s["arguments"])]
                if rule == "duplicate_success":
                    just = s["status"] == "ok" and json.dumps(s["result"], sort_keys=True) == json.dumps(prev[-1].result, sort_keys=True)
                elif rule in ("repeat_after_permanent_error", "retry_limit"):
                    just = s["status"] == "error"
                elif rule in ("unknown_tool", "missing_required"):
                    just = s["status"] == "error"
                elif rule == "call_budget":
                    just = s["status"] == "error"
                else:  # final_turn: a call on the last turn always ends the episode with max_turns
                    just = True
                events.append({"turn": k, "rule": rule, "justified": just, "recorded_status": s["status"]})
            st.add(s["tool"], s["arguments"], obs_of(s))
            st.calls_used += 1
    return events


def reference_check(task_files):
    n_calls = n_blocks = 0
    rules = collections.Counter()
    for f in task_files:
        tasks = [json.loads(l) for l in open(ROOT / f)]
        store = TaskStore(tasks)
        for t in tasks:
            h = t["hidden"]
            for p in [h["oracle"]["steps"]] + [a["steps"] for a in h.get("alternatives", [])]:
                env = ToolEnv(store, CFG)
                env.reset(t["task_id"], 0)
                st = ObsState.new(t["prompt"], env.get_available_tools(), CFG.max_tool_calls, CFG.max_turns)
                for k, s in enumerate(p):
                    st.turn = k
                    v = guard_call(st, s["tool"], s["arguments"])
                    n_calls += 1
                    if v:
                        n_blocks += 1
                        rules[v[0]] += 1
                    obs = env.execute_tool(s["tool"], s["arguments"])
                    st.add(s["tool"], s["arguments"], obs)
                    st.calls_used = env.n_calls
    return {"task_files": task_files, "reference_calls": n_calls, "blocked": n_blocks, "by_rule": dict(rules)}


def main() -> int:
    run = ROOT / "results/p4f_runs/w2"
    tasks = {(t := json.loads(l))["task_id"]: t for l in open(ROOT / "data/processed/p4f/confirm_tasks.jsonl")}
    out = {"source": "P4-F w2 confirm rollouts", "models": {}, "reference_trajectories": None,
           "notes": "first intervention per episode = divergence point; later would-be blocks are not counterfactual"}
    for m in ["base", "e2", "d020", "s20w", "gs030", "t3", "t3s43"]:
        for fmt, suf in (("env", "confirm"), ("plain", "confirmplain")):
            rows = [json.loads(l) for l in open(run / f"{m}_{suf}.jsonl")]
            agg = collections.Counter()
            first_rules = collections.Counter()
            cov = collections.Counter()
            loop_eps = loop_cov = 0
            for ep in rows:
                t = tasks[ep["task_id"]]
                ev = replay_episode(t, ep)
                succ = ep["validation"]["success"]
                cls = None if succ else classify(t, ep)
                # an episode "loops" if it has an identical repeat of a successful call or ends by a limit
                keys, rep = set(), False
                for s in ep["trace"]:
                    kk = (s["tool"], canon(s["arguments"]))
                    if s["status"] == "ok":
                        rep |= kk in keys
                        keys.add(kk)
                looped = rep or ep["termination_reason"] != "final_answer"
                loop_eps += looped
                agg["episodes"] += 1
                agg["successful"] += succ
                if ev:
                    f0 = ev[0]
                    agg["episodes_with_intervention"] += 1
                    agg["first_justified"] += f0["justified"]
                    agg["first_unjustified"] += not f0["justified"]
                    agg["later_would_be_blocks"] += len(ev) - 1
                    first_rules[f0["rule"]] += 1
                    agg["intervened_successful_episodes"] += succ
                    agg["intervened_failed_episodes"] += not succ
                    if cls:
                        cov[cls] += 1
                    loop_cov += looped
                for e in ev:
                    agg["all_blocks"] += 1
                    agg["all_justified"] += e["justified"]
            fails = collections.Counter(classify(tasks[ep["task_id"]], ep) for ep in rows if not ep["validation"]["success"])
            n1 = agg["episodes_with_intervention"]
            out["models"][f"{m}:{fmt}"] = {
                **dict(agg), "first_rule": dict(first_rules),
                "first_intervention_false_positive_rate": round(agg["first_unjustified"] / n1, 4) if n1 else None,
                "all_blocks_false_positive_rate": round(1 - agg["all_justified"] / agg["all_blocks"], 4) if agg["all_blocks"] else None,
                "looping_episodes": loop_eps, "looping_episodes_intervened": loop_cov,
                "loop_false_negative_rate": round(1 - loop_cov / loop_eps, 4) if loop_eps else None,
                "failure_classes": dict(fails), "failure_classes_intervened": dict(cov),
                "coverage_by_class": {c: round(cov.get(c, 0) / n, 3) for c, n in fails.items()},
            }
    # breakdown of reference blocks (oracle vs alternative paths) is added by hand in the report step
    out["reference_trajectories"] = reference_check(["data/processed/p3/tasks_full.jsonl", "data/processed/p4f/confirm_tasks.jsonl",
                                                     "data/processed/p4g/dev_tasks.jsonl", "data/processed/p4g/confirm_tasks.jsonl"])
    (ROOT / "results/P4G_offline_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["models"].items():
        print(k, {x: v.get(x) for x in ("episodes", "successful", "episodes_with_intervention", "first_justified", "first_unjustified",
                                         "intervened_successful_episodes", "looping_episodes", "looping_episodes_intervened")},
              v["first_rule"], {c: f"{v['failure_classes_intervened'].get(c, 0)}/{n}" for c, n in v["failure_classes"].items()})
    print(out["reference_trajectories"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
