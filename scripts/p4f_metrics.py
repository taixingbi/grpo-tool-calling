"""Phase 4-F invocation / termination metrics (CPU). Complements scripts/p3_evaluate.py (success, invocation
precision/recall, unnecessary calls, multi-step, recovery, semantic arguments, refusals, invented optionals).

Environment episodes (tasks with tool_need=required):
  correct termination   ended with a final answer, every call-sufficiency check passed (evidence / event_created /
                        incident_state / attempted; no required tool missing) and no redundant call was made
  premature termination ended with a final answer while a call-sufficiency check failed and fewer successful calls
                        were made than the reference trajectory has steps
  force termination     ended by a limit (max turns / tool calls / context) instead of an answer (all tasks)
  repeated identical    calls identical (tool + arguments) to the immediately preceding call whose result was a
                        success (call level; retries after an error are excluded)
  calls per episode     attempted calls (all tasks)
GSM8K with tools (executed; `calculate` is a legitimate tool here): accuracy = last number of the final answer equals
  gold; each episode is classified direct / calculate-only / irrelevant tool / no final answer; failures are split into
  inappropriate invocation (an irrelevant tool was called or no answer was produced) and reasoning (answered, wrong).
BFCL multi-turn: accuracy (official checker via scripts/bfcl_mt/score.py), force-termination rate, generations per
  turn, consecutive identical generations (a tool-call block repeated verbatim within a turn)."""
from __future__ import annotations

import json
import math
import re

SUFF = {"evidence", "event_created", "incident_state", "attempted"}
LIMITS = {"max_turns", "max_tool_calls", "max_prompt_tokens"}


def wilson(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def rate(k: int, n: int) -> dict:
    return {"rate": round(k / n, 4) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}


def env_termination(rows: list[dict], tasks: dict) -> dict:
    req = [r for r in rows if tasks[r["task_id"]]["hidden"]["tool_need"] == "required"]
    ct = pt = 0
    for r in req:
        v, t = r["validation"], tasks[r["task_id"]]
        suff = all(c["passed"] for c in v["checks"] if c["name"] in SUFF) and not v.get("required_tools_missing")
        if r["termination_reason"] == "final_answer":
            if suff and v.get("n_redundant_calls", 0) == 0:
                ct += 1
            elif not suff and v.get("n_ok_calls", 0) < len(t["hidden"]["oracle"]["steps"]):
                pt += 1
    rep = n_after_ok = 0
    calls = 0
    for r in rows:
        tr = r["trace"]
        calls += len(tr)
        for a, b in zip(tr, tr[1:]):
            if a["status"] == "ok":
                n_after_ok += 1
                rep += a["tool"] == b["tool"] and a["arguments"] == b["arguments"]
    return {"correct_termination": rate(ct, len(req)), "premature_termination": rate(pt, len(req)),
            "force_termination": rate(sum(r["termination_reason"] in LIMITS for r in rows), len(rows)),
            "repeated_identical_after_success": rate(rep, n_after_ok),
            "calls_per_episode": round(calls / max(1, len(rows)), 3)}


def _num(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except (ValueError, AttributeError):
        return None


def gsm_correct(answer: str | None, gold: str) -> bool:
    if not answer:
        return False
    nums = re.findall(r"-?\$?\d[\d,]*\.?\d*", answer)
    g, last = _num(gold), (_num(nums[-1]) if nums else None)
    return last is not None and g is not None and abs(last - g) < 1e-6


def gsm_tools(rows: list[dict], tasks: dict) -> dict:
    cls = {"direct": 0, "calculate_only": 0, "irrelevant_tool": 0, "no_final_answer": 0}
    ok = fail_invocation = fail_reasoning = 0
    for r in rows:
        tools = {s["tool"] for s in r["trace"]}
        gold = tasks[r["task_id"]]["hidden"]["checks"][0]["any_of"][0]
        answered = r["termination_reason"] == "final_answer"
        c = ("no_final_answer" if not answered else "direct" if not tools else
             "calculate_only" if tools <= {"calculate"} else "irrelevant_tool")
        cls[c] += 1
        good = answered and gsm_correct(r.get("final_answer"), gold)
        ok += good
        if not good:
            if c in ("irrelevant_tool", "no_final_answer"):
                fail_invocation += 1
            else:
                fail_reasoning += 1
    n = len(rows)
    return {"accuracy": rate(ok, n), "classes": {k: rate(v, n) for k, v in cls.items()},
            "any_tool_call": rate(sum(bool(r["trace"]) for r in rows), n),
            "failures": {"inappropriate_invocation": fail_invocation, "reasoning": fail_reasoning}}


def bfcl_mt(rollouts: list[dict], scored: dict) -> dict:
    n = len(rollouts)
    turns = gens = ident = blocks = 0
    for r in rollouts:
        for resp in r["result"]:
            turns += 1
            gens += len(resp)
            calls = [x for x in resp if "<tool_call>" in x]
            blocks += max(0, len(calls) - 1)
            ident += sum(a == b for a, b in zip(calls, calls[1:]))
    return {"accuracy": rate(sum(bool(scored[r["id"]]["valid"]) for r in rollouts), n),
            "force_termination": rate(sum(bool(r["force_quit"]) for r in rollouts), n),
            "generations_per_turn": round(gens / max(1, turns), 3),
            "consecutive_identical_calls": rate(ident, blocks), "identical_repeats_per_run": round(ident / max(1, n), 3)}


def load(p) -> list[dict]:
    return [json.loads(l) for l in open(p)]
