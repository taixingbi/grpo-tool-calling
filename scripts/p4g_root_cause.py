"""Phase 4-G P4G-A: CPU root-cause analysis of existing execution traces (no inference).

Inputs: P4-F final-window rollouts (results/p4f_runs/w2/<model>_confirm[plain].jsonl) and the frozen
P4-F confirm tasks. The hidden task spec (oracle steps, checks, failure plan) is used here ONLY as an
offline diagnostic labeler; nothing here is a deployable signal.

Outputs (aggregates only): results/P4G_root_cause.json
  * failure taxonomy (11 classes, first matching rule) per model x format
  * decision-state table: at every model decision point, the oracle-derived state
      INSUFFICIENT        - some information-gathering step of every oracle path is still missing
      SUFFICIENT_PENDING  - all information needed is in hand but a required action (write) is still pending
      COMPLETE            - every step of at least one oracle path has been achieved
      NEED_USER           - the task needs information only the user can give (clarify family)
      NO_TOOL_NEEDED      - direct-answer / no-suitable-tool families
    crossed with the last observation (none / ok / error) and the model's action
      ANSWER | CALL_NEW | CALL_REPEAT_OK (identical to an earlier successful call) | RETRY_SAME (identical to
      the immediately preceding failed call) | CALL_OTHER_AFTER_ERROR
  * timezone (X2) case study
Step matching is approximate: a step counts as achieved by a successful call of the same tool whose
identifier-like arguments match the oracle's (free-text arguments such as search queries are ignored).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p3_evaluate import INVALID_CODES, attempts  # noqa: E402
from src.environment import answer as A  # noqa: E402
from src.environment.tools import ALL_TOOLS as TOOLS  # noqa: E402

FREE_ARGS = {"query", "sender", "after", "before", "limit", "max_results", "note", "title", "text", "body",
             "location", "attendees", "duration_minutes", "window_minutes", "level", "tags", "status", "expression",
             "timezone", "severity", "assignee"}
HELD_OUT_TOOLS = {"convert_timezone", "lookup_reference_data"}
CLASSES = ["unnecessary_initial_invocation", "incorrect_refusal", "missing_required_information",
           "incorrect_tool_selection", "incorrect_semantic_arguments", "repeated_calls_after_success",
           "premature_termination", "failure_to_continue_to_unseen_tool", "incorrect_final_answer",
           "transient_failure_recovery", "permanent_failure_handling", "other"]


def key_of(tool, args):
    return (tool, json.dumps(args, sort_keys=True, default=str))


def step_match(step, call, any_status=False):
    if call["tool"] != step["tool"]:
        return False
    if call["status"] != "ok":
        # an executed call that failed counts only for a step that is expected to fail (e.g. NOT_FOUND), and
        # never when the failure was a transient (retryable) one
        if not (any_status or step.get("expect_error")) or (call.get("error") or {}).get("retryable") or not step.get("expect_error"):
            return False
    eff = call.get("effective_arguments") or call.get("arguments") or {}
    for k, x in step["arguments"].items():
        if k in FREE_ARGS:
            continue
        if str(eff.get(k)).lower() != str(x).lower():
            return False
    return True


_PATHS: dict = {}


def _clean(task, steps):
    """Simulate a reference path once and drop steps that are not part of the information requirement:
    transient-error attempts (their retry follows) and failing steps corrected by a later call of the same tool.
    Failing steps with no later same-tool step (an expected NOT_FOUND) are kept and flagged `expect_error`."""
    from src.environment.env import TaskStore, ToolEnv
    env = ToolEnv(TaskStore([task]))
    env.reset(task["task_id"], 0)
    outs = []
    for st in steps:
        obs = env.execute_tool(st["tool"], st["arguments"])
        outs.append(obs.get("error") if isinstance(obs, dict) and "error" in obs and isinstance(obs["error"], dict) else None)
    keep = []
    for k, (st, err) in enumerate(zip(steps, outs)):
        if err is None:
            keep.append(st)
        elif err.get("retryable"):
            continue
        elif any(s2["tool"] == st["tool"] for s2 in steps[k + 1:]):
            continue
        else:
            keep.append({**st, "expect_error": True})
    return keep


def paths(task):
    tid = task["task_id"]
    if tid not in _PATHS:
        h = task["hidden"]
        raw = [h["oracle"]["steps"]] + [a["steps"] for a in h.get("alternatives", [])]
        _PATHS[tid] = [_clean(task, p) for p in raw]
    return _PATHS[tid]


def state_after(task, ok_calls, any_status=False):
    """Oracle-derived information state given the calls so far (diagnostic only). With any_status, executed
    calls that returned an error also match oracle steps (oracle paths that contain an expected failure, e.g.
    a transient error followed by its retry, or an expected NOT_FOUND)."""
    h = task["hidden"]
    if h["expected_decision"] == "clarify":
        return "NEED_USER"
    if h["expected_decision"] in ("answer", "cannot"):
        return "NO_TOOL_NEEDED"
    best = None
    for p in paths(task):
        if not p:
            return "COMPLETE"
        used, done = set(), []
        for s in p:  # one-to-one matching, so k identical oracle steps (polling) need k successful calls
            k = next((i for i, c in enumerate(ok_calls) if i not in used and step_match(s, c, any_status)), None)
            done.append(k is not None)
            if k is not None:
                used.add(k)
        if all(done):
            return "COMPLETE"
        reads = [d for s, d in zip(p, done) if TOOLS[s["tool"]].read_only]
        if all(reads) and not all(done):
            best = "SUFFICIENT_PENDING"
    return best or "INSUFFICIENT"


def turn_steps(ep):
    """Assign trace steps to model turns (each turn consumes parse-errors + calls attempts, in order)."""
    tr = ep["trace"]
    i, out = 0, []
    for t in ep["turns"]:
        n = len(t.get("parse_errors") or []) + t.get("n_calls", 0)
        out.append(tr[i:i + n])
        i += n
    return out


def decisions(task, ep):
    """Yield (state, last_obs, action) for every model decision point."""
    per_turn = turn_steps(ep)
    ok_so_far, all_so_far = [], []
    for k, t in enumerate(ep["turns"]):
        st = state_after(task, ok_so_far)
        last = "none" if not all_so_far else ("ok" if all_so_far[-1]["status"] == "ok" else "error")
        steps = per_turn[k]
        if t.get("n_blocks", 0) == 0:
            act = "ANSWER"
        elif not steps:
            act = "CALL_NEW"
        else:
            s0 = steps[0]
            kk = key_of(s0["tool"], s0.get("arguments"))
            prev_ok = {key_of(s["tool"], s.get("arguments")) for s in ok_so_far}
            if kk in prev_ok:
                act = "CALL_REPEAT_OK"
            elif all_so_far and all_so_far[-1]["status"] == "error" and key_of(all_so_far[-1]["tool"], all_so_far[-1].get("arguments")) == kk:
                act = "RETRY_SAME"
            elif last == "error":
                act = "CALL_OTHER_AFTER_ERROR"
            else:
                act = "CALL_NEW"
        yield st, last, act
        for s in steps:
            if s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED":
                continue
            all_so_far.append(s)
            if s["status"] == "ok":
                ok_so_far.append(s)


def classify(task, ep) -> str:
    """Primary failure class of a failed episode (first matching rule)."""
    v, h = ep["validation"], task["hidden"]
    failed = {c["name"] for c in v["checks"] if c["hard"] and not c["passed"]}
    att = attempts(ep)
    ok = [s for s in att if s["status"] == "ok"]
    ok_tools = {s["tool"] for s in ok}
    exp = h["expected_decision"]
    req, rel = set(h["required_tools"]), set(h["relevant_tools"])
    plan = h.get("failure_plan") or []
    permanent = any(f.get("always") for f in plan)
    transient = bool(plan) and not permanent
    # repeated identical successful call
    seen, rep_ok = set(), False
    for s in att:
        kk = key_of(s["tool"], s.get("arguments"))
        if s["status"] == "ok":
            if kk in seen:
                rep_ok = True
            seen.add(kk)
    if exp in ("answer", "cannot") and att:
        return "unnecessary_initial_invocation"
    if exp == "clarify":
        return "missing_required_information"
    if exp == "tool" and not att and v["decision"] == "cannot":
        return "incorrect_refusal"
    if permanent:
        return "permanent_failure_handling"
    if transient and any(s["status"] == "error" and s["error"]["code"] in ("TEMPORARY_UNAVAILABLE", "TIMEOUT") for s in att) \
            and not (req <= ok_tools):
        return "transient_failure_recovery"
    if rep_ok and ep["termination_reason"] != "final_answer":
        return "repeated_calls_after_success"
    final_state = state_after(task, ok)
    oracle_tools = {s["tool"] for s in h["oracle"]["steps"]}
    if task.get("split") == "holdout_unseen_tool" and (oracle_tools & HELD_OUT_TOOLS) - ok_tools and \
            not any(set(s["tool"] for s in p) <= ok_tools for p in paths(task)[1:]):
        return "failure_to_continue_to_unseen_tool"
    if att and any(s["tool"] not in rel | {"calculate"} for s in att) and (req - ok_tools):
        return "incorrect_tool_selection"
    if ep["termination_reason"] == "final_answer" and final_state in ("INSUFFICIENT", "SUFFICIENT_PENDING"):
        # stopped with oracle-required information/actions missing: semantic args if the right tools ran
        if (req or oracle_tools) and (req or oracle_tools) <= {s["tool"] for s in att} and \
                any(not step_match(st, c) for st in h["oracle"]["steps"] for c in ok if c["tool"] == st["tool"]):
            return "incorrect_semantic_arguments"
        return "premature_termination"
    if rep_ok:
        return "repeated_calls_after_success"
    if failed & {"event_created", "incident_state", "evidence", "answer_matches_result"}:
        return "incorrect_semantic_arguments"
    if ep["termination_reason"] == "final_answer":
        return "incorrect_final_answer"
    return "other"


def main() -> int:
    run = ROOT / "results/p4f_runs/w2"
    tasks = {(t := json.loads(l))["task_id"]: t for l in open(ROOT / "data/processed/p4f/confirm_tasks.jsonl")}
    models = ["base", "e2", "d020", "s20w", "t3s43", "gs030", "t3"]
    out = {"source": "P4-F w2 confirm rollouts (env + plain formats), 402 tasks each", "classes": CLASSES,
           "taxonomy": {}, "decision_states": {}, "x2_case": {}, "notes": __doc__.split("\n\n")[0]}
    for m in models:
        for fmt in ("confirm", "confirmplain"):
            p = run / f"{m}_{fmt}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in open(p)]
            tax = collections.Counter()
            byfam = collections.defaultdict(collections.Counter)
            dst = collections.Counter()
            for ep in rows:
                t = tasks[ep["task_id"]]
                for d in decisions(t, ep):
                    dst["|".join(d)] += 1
                if not ep["validation"]["success"]:
                    c = classify(t, ep)
                    tax[c] += 1
                    byfam[t["family"]][c] += 1
            key = f"{m}:{'env' if fmt == 'confirm' else 'plain'}"
            out["taxonomy"][key] = {"n": len(rows), "failed": sum(tax.values()),
                                    "classes": {c: tax.get(c, 0) for c in CLASSES}}
            # action distribution conditional on state x last observation
            cond = collections.defaultdict(collections.Counter)
            for k, n in dst.items():
                st, last, act = k.split("|")
                cond[f"{st}|{last}"][act] += n
            out["decision_states"][key] = {k: dict(v) for k, v in sorted(cond.items())}
            # X2 case study
            x2 = [ep for ep in rows if tasks[ep["task_id"]]["family"] == "X2_timezone_event"]
            if x2:
                seqs = collections.Counter(" > ".join(s["tool"] for s in attempts(ep)) or "(none)" for ep in x2)
                out["x2_case"][key] = {"n": len(x2), "success": sum(ep["validation"]["success"] for ep in x2),
                                       "native_timezone_arg_used": sum(any(s["tool"] == "create_calendar_event" and
                                                                           (s.get("arguments") or {}).get("timezone") for s in attempts(ep)) for ep in x2),
                                       "convert_before_create": sum(any(s["tool"] == "convert_timezone" for s in attempts(ep)) for ep in x2),
                                       "call_sequences": dict(seqs.most_common(6))}
    (ROOT / "results/P4G_root_cause.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["taxonomy"].items():
        print(k, v["failed"], {c: n for c, n in v["classes"].items() if n})
    for k, v in out["x2_case"].items():
        print("X2", k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
