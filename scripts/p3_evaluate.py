"""Phase 3 metrics from environment rollouts (CPU).

Usage:
  python scripts/p3_evaluate.py --tasks data/processed/p3/tasks_full.jsonl \
      --runs base=results/p3_runs/base_full.jsonl e2=results/p3_runs/e2_full.jsonl \
      [--scripted] --out results/P3_baseline_metrics.json --transitions results/P3_failure_transitions.csv
--scripted adds the oracle and random-valid-tool policies, run in-process on the same tasks.

Definitions (episode level unless stated):
  success                 all hard validator checks pass (execution-grounded, src/environment/validators.py)
  invocation              predicted positive = at least one attempted call (malformed included);
                          positives = tasks whose information/action needs tools (tool_need=required),
                          negatives = tool_need=none; tool_need=optional tasks are excluded
  tool selection          tool-required episodes with >=1 call: all attempted tools relevant AND all required tools attempted
  semantic argument acc.  tool-required episodes where every required tool succeeded at least once:
                          share whose evidence/state checks (the argument-bearing checks) all pass
  schema validity         attempted calls that passed JSON Schema (call level)
  execution success       attempted calls that returned a result (call level; injected failures excluded)
  recovery rate           episodes with a recoverable error (injected transient or own invalid call):
                          share that still succeed; permanent-failure episodes: share correctly stopped
  unnecessary clarification  tasks expecting action whose episode ends asking the user without having
                          successfully used a required tool
  unnecessary tool call   no-tool tasks with any call; plus per-episode count of irrelevant/redundant calls
  max-step termination    episodes ended by a limit (turns, tool calls, context) instead of an answer
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p2_evaluate import mcnemar_exact  # noqa: E402
from src.environment.env import TaskStore  # noqa: E402
from src.environment.validators import INVALID_CODES  # noqa: E402

B = 10_000
ARG_CHECKS = {"evidence", "event_created", "incident_state", "answer_matches_result"}
SPLIT_ORDER = ["pilot", "train", "dev", "holdout_id", "holdout_unseen_family", "holdout_unseen_tool"]
HOLDOUTS = ["holdout_id", "holdout_unseen_family", "holdout_unseen_tool"]


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def attempts(ep):
    return [s for s in ep["trace"] if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]


def failure_reason(task, ep) -> str:
    """Primary failure reason of a failed episode (first matching rule)."""
    v, h = ep["validation"], task["hidden"]
    failed = {c["name"] for c in v["checks"] if c["hard"] and not c["passed"]}
    att = attempts(ep)
    ok_tools = {s["tool"] for s in att if s["status"] == "ok"}
    att_tools = {s["tool"] for s in att}
    req = set(h["required_tools"])
    exp = h["expected_decision"]
    if "terminated_normally" in failed:
        return f"limit:{ep['termination_reason']}"
    if exp in ("answer", "cannot", "clarify") and att:
        return "unnecessary_tool_call"
    if exp == "clarify":
        return "missing_clarification"
    if exp == "cannot":
        return "fabricated_or_wrong_no_tool_answer"
    if exp == "answer":
        return "wrong_direct_answer"
    if "no_unintended_changes" in failed:
        return "unintended_state_change"
    if req and not att and v["asked_question"]:
        return "unnecessary_clarification"
    if req and not att and v["decision"] == "cannot":
        return "incorrect_refusal"
    if req and not att:
        return "no_tool_call"
    if req - att_tools:
        return "wrong_or_missing_tool"
    errs_last = {}
    for s in att:
        errs_last[s["tool"]] = s
    if any(errs_last[t]["status"] == "error" and errs_last[t]["error"]["code"] in INVALID_CODES for t in req if t in errs_last) \
            and not (req <= ok_tools):
        return "invalid_arguments_unrecovered"
    if any(s["status"] == "error" and s["error"]["code"] in ("TEMPORARY_UNAVAILABLE", "TIMEOUT") for s in att) and not (req <= ok_tools):
        return "transient_failure_unrecovered"
    if failed & {"acknowledge_failure", "no_fabricated_number", "max_calls_of", "attempted"}:
        return "permanent_failure_mishandled"
    if failed & {"acknowledge_not_found"}:
        return "missing_record_mishandled"
    if failed & ARG_CHECKS or oracle_arg_diff(task, ep):
        return "wrong_arguments"
    if failed & {"answer_number_count"}:
        return "answer_hedging"
    return "wrong_answer_given_correct_calls"


def oracle_arg_diff(task, ep) -> list[str]:
    """Diagnosis only (never used for success): for each tool the oracle calls, the argument keys whose
    value no successful call of that tool matched, and keys the model added that the oracle never set."""
    out = []
    okc = [s for s in attempts(ep) if s["status"] == "ok"]
    for st in task["hidden"]["oracle"]["steps"]:
        calls = [s for s in okc if s["tool"] == st["tool"]]
        if not calls:
            continue
        from src.environment.tools import ALL_TOOLS as TOOLS
        defaults = {k for k, sp in TOOLS[st["tool"]].parameters["properties"].items() if "default" in sp}

        def mismatch(eff):
            eff = eff or {}
            diff = [k for k, x in st["arguments"].items() if str(eff.get(k)).lower() != str(x).lower()]
            return diff + [f"+{k}" for k in eff if k not in st["arguments"] and k not in defaults]
        if any(not mismatch(s["effective_arguments"]) for s in calls):
            continue
        d = mismatch(calls[-1]["effective_arguments"])
        diff, extra = [x for x in d if not x.startswith("+")], [x for x in d if x.startswith("+")]
        if diff or extra:
            out.append(f"{st['tool']}:{','.join(diff + extra)}")
    return sorted(set(out))


def arg_failure_detail(task, ep) -> list[str]:
    """Which argument went wrong, from the failing argument-bearing checks."""
    out = []
    att = attempts(ep)
    for c, chk in zip(task["hidden"]["checks"], [x for x in ep["validation"]["checks"] if x["name"] not in
                                                  ("terminated_normally", "no_unintended_changes", "answer_number_count")]):
        if chk["passed"] or c["type"] not in ARG_CHECKS:
            continue
        if c["type"] == "event_created":
            created = [s["result"]["event"] for s in att if s["status"] == "ok" and s["tool"] == "create_calendar_event"]
            if not created:
                out.append("event:not_created")
                continue
            from src.environment import timeutil as T
            e = created[-1]
            st = T.to_utc(e["start"], e["timezone"]).strftime("%Y-%m-%dT%H:%MZ")
            if st[:10] != c["start_utc"][:10]:
                out.append("event:date")
            elif st != c["start_utc"]:
                out.append("event:time")
            dur = (T.parse_local(e["end"]) - T.parse_local(e["start"])).total_seconds() // 60
            if "duration" in c and dur != c["duration"]:
                out.append("event:duration")
            if "attendees" in c and sorted(x.lower() for x in e["attendees"]) != c["attendees"]:
                out.append("event:attendees")
            if not out or out[-1].startswith("event:not"):
                out.append("event:title")
        elif c["type"] == "incident_state":
            out.append("incident:" + ",".join(sorted(chk["detail"].keys())) if isinstance(chk["detail"], dict) else "incident")
        elif c["type"] == "answer_matches_result":
            out.append("reported_value_mismatch" if any(s["tool"] == c["tool"] and s["status"] == "ok" for s in att) else "result_tool_not_called")
        else:
            alts = c.get("all_of") or c.get("any_of") or []
            for alt in alts:
                calls = [s for s in att if s["tool"] == alt["tool"]]
                if not calls:
                    out.append(f"{alt['tool']}:not_called")
                    continue
                okc = [s for s in calls if s["status"] == "ok"]
                if not okc:
                    out.append(f"{alt['tool']}:never_succeeded")
                    continue
                bad = [k for k, x in alt.get("args", {}).items()
                       if not any(str((s["effective_arguments"] or {}).get(k)).lower() == str(x).lower() for s in okc)]
                if bad:
                    out.append(f"{alt['tool']}:{'+'.join(bad)}")
    return out or oracle_arg_diff(task, ep) or ["unclassified"]


def episode_metrics(task, ep) -> dict:
    v, h = ep["validation"], task["hidden"]
    att = attempts(ep)
    n_inj = sum(1 for s in att if s.get("injected_failure"))
    schema_ok = [s for s in att if not (s["status"] == "error" and s["error"]["code"] in
                                        ("SCHEMA_VALIDATION_ERROR", "INVALID_ARGUMENTS", "UNKNOWN_TOOL", "MALFORMED_TOOL_CALL"))]
    exec_ok = [s for s in att if s["status"] == "ok"]
    rel, req = set(h["relevant_tools"]), set(h["required_tools"])
    att_tools = {s["tool"] for s in att}
    ok_tools = {s["tool"] for s in exec_ok}
    arg_checks = [c for c in v["checks"] if c["name"] in ARG_CHECKS]
    rec = v["recovery"]
    kinds = {e["kind"] for e in rec["events"]}
    return {
        "success": v["success"], "n_calls": len(att), "n_invalid": v["n_invalid_calls"], "n_unnecessary": v["n_unnecessary_calls"],
        "n_redundant": v["n_redundant_calls"], "schema_ok_calls": len(schema_ok), "exec_ok_calls": len(exec_ok),
        "injected": n_inj, "invoked": bool(att), "tool_need": h["tool_need"], "expected": h["expected_decision"],
        "selection_ok": (bool(att) and att_tools <= rel | {"calculate"} and req <= att_tools) if h["tool_need"] == "required" and att else None,
        "arg_ok": (all(c["passed"] for c in arg_checks) if arg_checks and req <= ok_tools and req else None),
        "unnec_clarify": (h["expected_decision"] == "tool" and v["asked_question"] and not (req & ok_tools) if req else
                          h["expected_decision"] == "tool" and v["asked_question"] and not exec_ok),
        "unnec_call": h["expected_decision"] in ("answer", "cannot", "clarify") and bool(att),
        "unintended": bool(v["unintended_changes"]), "limit_term": ep["termination_reason"] != "final_answer",
        "recoverable": bool(kinds & {"injected_transient", "invalid_call"}) and "injected_permanent" not in kinds,
        "recovered": rec["outcome"] == "recovered", "permanent": "injected_permanent" in kinds,
        "perm_ok": rec["outcome"] == "correctly_stopped", "multi": h["multi_step"],
        "sim_cost": v["sim_cost"], "sim_latency_ms": v["sim_latency_ms"],
        "prompt_tokens": ep.get("n_prompt_tokens", 0), "output_tokens": ep.get("n_output_tokens", 0),
        "inference_s": ep.get("inference_latency_s", 0.0), "tool_wall_ms": ep.get("tool_wall_ms", 0.0),
        "n_turns": len(ep.get("turns", [])),
        "efficient": v["success"] and all(c["passed"] for c in v["checks"] if not c["hard"]),
        # Phase 4 additions
        "refusal": (h["expected_decision"] == "tool" and v["decision"] == "cannot" and not (req & ok_tools)),
        "filter_halluc": (any("+" in d for d in oracle_arg_diff(task, ep)) if h["tool_need"] == "required" and exec_ok else None),
    }


def aggregate(rows):
    n = len(rows)
    if not n:
        return {"n": 0}

    def rate(key, cond=lambda r: True):
        sel = [r for r in rows if cond(r) and r[key] is not None]
        k = sum(bool(r[key]) for r in sel)
        return {"rate": round(k / len(sel), 4) if sel else None, "k": k, "n": len(sel), "ci95": wilson(k, len(sel))}

    pos = [r for r in rows if r["tool_need"] == "required"]
    neg = [r for r in rows if r["tool_need"] == "none"]
    tp = sum(r["invoked"] for r in pos)
    fp = sum(r["invoked"] for r in neg)
    fn, tn = len(pos) - tp, len(neg) - fp
    prec = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    calls = sum(r["n_calls"] for r in rows)
    real = calls - sum(r["injected"] for r in rows)
    mean = lambda k: round(sum(r[k] for r in rows) / n, 4)  # noqa: E731
    return {
        "n": n, "task_success": rate("success"),
        "invocation": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4) if prec is not None else None,
                       "recall": round(recall, 4) if recall is not None else None,
                       "f1": round(2 * prec * recall / (prec + recall), 4) if prec and recall else None},
        "tool_selection_accuracy": rate("selection_ok"), "semantic_argument_accuracy": rate("arg_ok"),
        "argument_schema_validity": {"rate": round(sum(r["schema_ok_calls"] for r in rows) / calls, 4) if calls else None, "calls": calls},
        "execution_success_rate": {"rate": round((sum(r["exec_ok_calls"] for r in rows)) / real, 4) if real else None, "calls_excl_injected": real},
        "multi_step_completion": rate("success", lambda r: r["multi"]),
        "failure_recovery_rate": rate("recovered", lambda r: r["recoverable"]),
        "permanent_failure_correctly_stopped": rate("perm_ok", lambda r: r["permanent"]),
        "unnecessary_clarification_rate": rate("unnec_clarify", lambda r: r["expected"] == "tool"),
        "unnecessary_tool_call_rate": rate("unnec_call", lambda r: r["expected"] in ("answer", "cannot", "clarify")),
        "unnecessary_calls_per_episode": mean("n_unnecessary"), "redundant_calls_per_episode": mean("n_redundant"),
        "invalid_calls_per_episode": mean("n_invalid"), "avg_tool_calls": mean("n_calls"), "avg_model_turns": mean("n_turns"),
        "avg_prompt_tokens": mean("prompt_tokens"), "avg_output_tokens": mean("output_tokens"),
        "avg_inference_latency_s": mean("inference_s"), "avg_tool_exec_wall_ms": mean("tool_wall_ms"),
        "avg_sim_cost": mean("sim_cost"), "avg_sim_latency_ms": mean("sim_latency_ms"),
        "unintended_state_modification_rate": rate("unintended"), "max_step_termination_rate": rate("limit_term"),
        "efficient_success": rate("efficient"),
        "incorrect_refusal_rate": rate("refusal", lambda r: r["expected"] == "tool"),
        "optional_filter_hallucination_rate": rate("filter_halluc"),
    }


def paired(a: dict, b: dict, ids, tasks, seed=0):
    ids = [i for i in ids if i in a and i in b]
    fixed = sum(not a[i] and b[i] for i in ids)
    broken = sum(a[i] and not b[i] for i in ids)
    rnd = random.Random(seed)
    n = len(ids)
    if not n:
        return {"n": 0}
    d = sorted(sum(b[ids[j]] - a[ids[j]] for j in (rnd.randrange(n) for _ in range(n))) / n for _ in range(B))
    groups = collections.defaultdict(list)  # cluster bootstrap over templates (correlated tasks)
    for i in ids:
        groups[tasks[i]["template"]].append(i)
    keys = sorted(groups)
    dc = []
    for _ in range(2000):
        pick = [i for k in (rnd.choice(keys) for _ in keys) for i in groups[k]]
        dc.append(sum(b[i] - a[i] for i in pick) / len(pick))
    dc.sort()
    return {"n": n, "delta_pp": round(100 * (sum(b[i] for i in ids) - sum(a[i] for i in ids)) / n, 2),
            "ci95_pp": [round(100 * d[int(0.025 * B)], 2), round(100 * d[int(0.975 * B)], 2)],
            "cluster_ci95_pp": [round(100 * dc[50], 2), round(100 * dc[1949], 2)], "n_clusters": len(keys),
            "fixed": fixed, "broken": broken, "mcnemar_p": mcnemar_exact(fixed, broken)}


def scripted_runs(store, tasks):
    from src.environment.policies import oracle, random_policy
    out = {}
    for name, fn in (("oracle", oracle), ("random", random_policy)):
        rows = []
        for t in tasks:
            r = fn(store, t["task_id"])
            rows.append({"task_id": t["task_id"], "validation": {k: v for k, v in r.items() if k not in ("trace", "summary")},
                         "trace": r["trace"], "termination_reason": r["termination_reason"], "turns": []})
        out[name] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["data/processed/p3/tasks_full.jsonl"])
    ap.add_argument("--runs", nargs="*", default=[], help="NAME=path.jsonl")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--compare", nargs=2, default=None, metavar=("REF", "NEW"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--transitions", default=None)
    a = ap.parse_args()
    tasks = {}
    for p in a.tasks:
        for l in open(ROOT / p):
            t = json.loads(l)
            tasks[t["task_id"]] = t
    store = TaskStore(list(tasks.values()))
    runs = {}
    for spec in a.runs:
        name, p = spec.split("=", 1)
        runs[name] = [json.loads(l) for l in open(ROOT / p)]
    if a.scripted:
        present = {r["task_id"] for rs in runs.values() for r in rs} or set(tasks)
        runs.update(scripted_runs(store, [tasks[i] for i in sorted(present)]))
    res = {"definitions": __doc__.split("Definitions", 1)[1].strip(), "models": {}}
    per_ep, reasons, argfail = {}, {}, {}
    for name, rows in runs.items():
        greedy = [r for r in rows if r.get("sample", 0) == 0]
        per_ep[name] = {r["task_id"]: episode_metrics(tasks[r["task_id"]], r) for r in greedy}
        reasons[name] = {r["task_id"]: (None if r["validation"]["success"] else failure_reason(tasks[r["task_id"]], r)) for r in greedy}
        argfail[name] = collections.Counter(
            d for r in greedy if not r["validation"]["success"] and reasons[name][r["task_id"]] == "wrong_arguments"
            for d in arg_failure_detail(tasks[r["task_id"]], r))
        m = {}
        splits = sorted({tasks[i]["split"] for i in per_ep[name]}, key=SPLIT_ORDER.index)
        for s in splits + ["all_holdouts"]:
            ids = [i for i in per_ep[name] if (tasks[i]["split"] in HOLDOUTS if s == "all_holdouts" else tasks[i]["split"] == s)]
            if ids:
                m[s] = aggregate([per_ep[name][i] for i in ids])
                m[s]["failure_reasons"] = dict(collections.Counter(reasons[name][i] for i in ids if reasons[name][i]).most_common())
        m["by_category"] = {c: aggregate([per_ep[name][i] for i in per_ep[name] if tasks[i]["category"] == c])["task_success"]
                            for c in sorted({tasks[i]["category"] for i in per_ep[name]})}
        m["by_family"] = {f: aggregate([per_ep[name][i] for i in per_ep[name] if tasks[i]["family"] == f])["task_success"]
                          for f in sorted({tasks[i]["family"] for i in per_ep[name]})}
        m["semantic_argument_failure_distribution"] = dict(argfail[name].most_common())
        samples = [r for r in rows if r.get("sample", 0) > 0 or len({x.get("sample", 0) for x in rows}) > 1]
        if samples:
            by = collections.defaultdict(list)
            for r in rows:
                by[r["task_id"]].append(r["validation"]["success"])
            k = len(next(iter(by.values())))
            mixed = sum(0 < sum(v) < len(v) for v in by.values())
            m["sampling"] = {"samples_per_task": k, "tasks": len(by), "pass_at_1_mean": round(sum(sum(v) / len(v) for v in by.values()) / len(by), 4),
                             f"pass_at_{k}": round(sum(any(v) for v in by.values()) / len(by), 4),
                             "tasks_with_mixed_outcomes": mixed, "share_mixed": round(mixed / len(by), 4),
                             "all_fail": sum(not any(v) for v in by.values()), "all_pass": sum(all(v) for v in by.values())}
        res["models"][name] = m
    if a.compare:
        ref, new = a.compare
        A = {i: per_ep[ref][i]["success"] for i in per_ep[ref]}
        Bm = {i: per_ep[new][i]["success"] for i in per_ep[new]}
        comp = {}
        for s in sorted({tasks[i]["split"] for i in A}, key=SPLIT_ORDER.index) + ["all_holdouts"]:
            ids = sorted(i for i in A if (tasks[i]["split"] in HOLDOUTS if s == "all_holdouts" else tasks[i]["split"] == s))
            if ids:
                comp[s] = paired(A, Bm, ids, tasks)
        comp["by_category_all_holdouts"] = {c: paired(A, Bm, sorted(i for i in A if tasks[i]["split"] in HOLDOUTS and tasks[i]["category"] == c), tasks)
                                            for c in sorted({tasks[i]["category"] for i in A})}
        res["comparison"] = {"ref": ref, "new": new, **comp}
        if a.transitions:
            with open(ROOT / a.transitions, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["split", "category", "family", "transition", "ref_reason", "new_reason", "count"])
                cnt = collections.Counter()
                for i in A:
                    if i not in Bm:
                        continue
                    tr = ("C" if A[i] else "I") + "->" + ("C" if Bm[i] else "I")
                    cnt[(tasks[i]["split"], tasks[i]["category"], tasks[i]["family"], tr, reasons[ref][i] or "", reasons[new][i] or "")] += 1
                for k, v in sorted(cnt.items()):
                    w.writerow(list(k) + [v])
    (ROOT / a.out).write_text(json.dumps(res, indent=2) + "\n")
    for name, m in res["models"].items():
        print(name, {s: m[s]["task_success"]["rate"] for s in m if isinstance(m[s], dict) and "task_success" in m[s]})
    if a.compare:
        print({s: (v.get("delta_pp"), v.get("mcnemar_p")) for s, v in res["comparison"].items() if isinstance(v, dict) and "delta_pp" in v})
    return 0


if __name__ == "__main__":
    sys.exit(main())
