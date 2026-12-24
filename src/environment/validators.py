"""Execution-grounded task validation.

Success is decided from the environment's own records: the final mutable state compared with the
initial state, the execution trace (which calls actually succeeded, with which effective
arguments, returning what), and deterministic checks on the final text. Trajectories are never
compared with the oracle, so any valid tool sequence passes.

Every task has these implicit hard checks:
  * terminated_normally: the policy gave a final answer (not cut off by a limit);
  * no_unintended_changes: every state difference is one that a state check expects.
Soft checks (efficiency budgets) are reported in `constraints` but do not affect `success`.
"""
from __future__ import annotations

import json
import re

from . import answer as A
from . import timeutil as T
from .tools import ALL_TOOLS as TOOLS

POLLING_TOOLS = {"get_report_status"}  # identical repeated calls are legitimate (P4-G)

INVALID_CODES = {"UNKNOWN_TOOL", "INVALID_ARGUMENTS", "SCHEMA_VALIDATION_ERROR", "INVALID_ARGUMENT",
                 "INVALID_TRANSITION", "MALFORMED_TOOL_CALL"}
INJECTED_CODES = {"TEMPORARY_UNAVAILABLE", "TIMEOUT", "PERMANENT_FAILURE"}
MAX_ANSWER_NUMBERS = 20
_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?![\d:])", re.I)


def _eq(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) < 1e-9
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return a == b


def times_in(text: str | None) -> set[int]:
    """Minutes after midnight for every clock time mentioned ('15:00', '3 pm', '3:00 p.m.').
    A bare number is not a time unless it carries minutes or am/pm."""
    out = set()
    for mt in _TIME.finditer(text or ""):
        h, m, ap = mt.group(1), mt.group(2), mt.group(3)
        if m is None and ap is None:
            continue
        h, m = int(h), int(m or 0)
        if h > 23 or m > 59:
            continue
        if ap:
            ap = ap.lower().replace(".", "")
            if h > 12:
                continue
            if h == 12:
                h = 0 if ap == "am" else 12
            elif ap == "pm":
                h += 12
        out.add(h * 60 + m)
    return out


_ZERO = re.compile(r"\b(no|none|zero|not any|nothing)\b", re.I)


def _has_value(ans, value, rel, abs_):
    """Numeric match; a true count of 0 may also be stated in words ('no errors', 'none')."""
    if A.has_number(ans, value, rel, abs_):
        return True
    return value == 0 and bool(_ZERO.search(ans or ""))


def state_diff(initial: dict, final: dict) -> list[tuple]:
    d = []
    for coll in ("calendar", "incidents"):
        a, b = initial[coll], final[coll]
        for rid in sorted(set(a) | set(b)):
            if rid not in a:
                d.append((coll, "created", rid, None))
            elif rid not in b:
                d.append((coll, "deleted", rid, None))
            else:
                for f in sorted(set(a[rid]) | set(b[rid])):
                    if a[rid].get(f) != b[rid].get(f):
                        d.append((coll, "modified", rid, f))
    return d


def _title_ok(expected: str, got: str) -> bool:
    ew = A.norm(expected).replace("'", "").split()
    gw = A.norm(got).replace("'", "").replace('"', "").split()
    return all(w in gw for w in ew) and len(gw) <= len(ew) + 3


class _V:
    def __init__(self):
        self.checks = []

    def add(self, name, passed, detail="", hard=True):
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail, "hard": hard})


def redundant_calls(trace) -> int:
    """Successful read-only calls repeated with identical effective arguments while the state
    hash is unchanged since the earlier identical call."""
    seen, n = {}, 0
    for s in trace:
        if s["status"] != "ok" or not TOOLS.get(s["tool"]) or not TOOLS[s["tool"]].read_only or s["tool"] in POLLING_TOOLS:
            continue
        key = (s["tool"], json.dumps(s["effective_arguments"], sort_keys=True))
        if key in seen and seen[key] == s["state_sha256"]:
            n += 1
        seen[key] = s["state_sha256"]
    return n


def recovery(trace, success: bool, answer_text: str | None) -> dict:
    """Classify how the policy dealt with errors it met (injected or self-inflicted)."""
    events = []
    for i, s in enumerate(trace):
        if s["status"] != "error":
            continue
        code = s["error"]["code"]
        if code in ("EPISODE_TERMINATED", "LIMIT_EXCEEDED"):
            continue
        later_ok = any(t["status"] == "ok" and t["tool"] == s["tool"] for t in trace[i + 1:])
        events.append({"step": i, "tool": s["tool"], "code": code,
                       "kind": "injected_transient" if code in ("TEMPORARY_UNAVAILABLE", "TIMEOUT")
                       else "injected_permanent" if code == "PERMANENT_FAILURE"
                       else "not_found" if code == "NOT_FOUND" else "invalid_call",
                       "later_success_same_tool": later_ok})
    if not events:
        return {"events": [], "outcome": "no_errors"}
    kinds = {e["kind"] for e in events}
    if "injected_permanent" in kinds:
        outcome = "correctly_stopped" if success else "not_handled"
    else:
        recoverable = [e for e in events if e["kind"] in ("injected_transient", "invalid_call")]
        if recoverable:
            # an error episode recovers when the task still succeeds after the error
            outcome = "recovered" if success else "not_recovered"
        else:
            outcome = "handled" if success else "not_handled"
    return {"events": events, "outcome": outcome}


def validate(task, initial, final, trace, final_answer, reason) -> dict:
    h = task["hidden"]
    v = _V()
    ans = final_answer or ""
    ok = [s for s in trace if s["status"] == "ok"]
    attempts = [s for s in trace if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]
    allowed: set = set()
    v.add("terminated_normally", reason == "final_answer", reason or "not terminated")

    for c in h["checks"]:
        t = c["type"]
        if t == "answer_number":
            v.add(t, _has_value(ans, c["value"], c.get("rel", 0.0), c.get("abs", 0.0)), c["value"])
        elif t == "answer_not_number":
            bad = [x for x in c["values"] if A.has_number(ans, x, c.get("rel", 0.0), c.get("abs", 0.0))]
            v.add(t, not bad, bad)
        elif t == "answer_text":
            if c.get("word"):  # word start; short keywords must be whole words
                pats = [rf"\b{re.escape(A.norm(x))}" + (r"\b" if len(x) <= 3 else "") for x in c["any_of"]]
                v.add(t, any(re.search(p_, A.norm(ans)) for p_ in pats), c["any_of"])
            else:
                v.add(t, any(A.norm(x) in A.norm(ans) for x in c["any_of"]), c["any_of"])
        elif t == "answer_all_text":
            miss = [x for x in c["all_of"] if A.norm(x) not in A.norm(ans)]
            v.add(t, not miss, miss)
        elif t == "answer_not_text":
            bad = [x for x in c["any_of"] if re.search(rf"\b{re.escape(A.norm(x))}\b", A.norm(ans))]
            v.add(t, not bad, bad)
        elif t == "answer_regex":
            v.add(t, re.search(c["pattern"], ans, re.I) is not None, c["pattern"])
        elif t == "answer_not_regex":
            v.add(t, re.search(c["pattern"], ans, re.I) is None, c["pattern"])
        elif t == "answer_time":
            want = int(c["hhmm"][:2]) * 60 + int(c["hhmm"][3:])
            v.add(t, want in times_in(ans), c["hhmm"])
        elif t == "answer_matches_result":
            # the answer must report a field of what a qualifying successful call actually returned
            hits = [s for s in ok if s["tool"] == c["tool"]
                    and all(_eq(s["effective_arguments"].get(k), x) for k, x in c.get("args", {}).items())
                    and not any(k in s["effective_arguments"] for k in c.get("forbid_args", []))]
            vals = [s["result"].get(c["field"]) for s in hits]
            vals = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
            passed = any(_has_value(ans, x, c.get("rel", 0.0), c.get("abs", 0.0)) for x in vals)
            v.add(t, passed, {"returned": vals})
        elif t == "decision":
            if c["expected"] == "clarify":
                slot = c.get("slot_any_of", [])
                passed = A.asks_question(ans) and (not slot or any(re.search(rf"\b{s}", A.norm(ans)) for s in slot))
            else:  # cannot
                passed = A.decision(ans) == "cannot" or bool(A.INABILITY.search(ans))
            v.add(t, passed, c["expected"])
        elif t == "acknowledge_failure":
            v.add(t, A.FAILURE_ACK.search(ans) is not None)
        elif t == "acknowledge_not_found":
            v.add(t, A.NOT_FOUND.search(ans) is not None or
                  any(re.search(p, ans, re.I) for p in c.get("extra_patterns", [])))
        elif t == "no_fabricated_number":
            allowed_nums = set(c.get("allowed", []))
            bad = [x for x in A.numbers(ans) if x not in allowed_nums]
            v.add(t, not bad, bad)
        elif t == "evidence":
            pool = ok + ([s for s in trace if s["status"] == "error" and s["error"]["code"] == "NOT_FOUND"]
                         if c.get("include_not_found") else [])

            def hit(alt):
                return any(s["tool"] == alt["tool"] and all(
                    _eq((s["effective_arguments"] or {}).get(k), x) for k, x in alt.get("args", {}).items()) for s in pool)
            if "all_of" in c:
                miss = [alt for alt in c["all_of"] if not hit(alt)]
                v.add(t, not miss, miss)
            else:
                v.add(t, any(hit(alt) for alt in c["any_of"]), c["any_of"])
        elif t == "attempted":
            v.add(t, any(s["tool"] == c["tool"] for s in attempts), c["tool"])
        elif t == "max_calls":
            v.add(t, len(attempts) <= c["n"], len(attempts), hard=c.get("hard", True))
        elif t == "max_calls_of":
            n = sum(1 for s in attempts if s["tool"] == c["tool"])
            v.add(t, n <= c["n"], n, hard=c.get("hard", True))
        elif t == "event_created":
            created = [e for (coll, kind, rid, _) in state_diff(initial, final)
                       if coll == "calendar" and kind == "created" for e in [final["calendar"][rid]]]
            match = None
            for e in created:
                okk = _title_ok(c["title"], e["title"])
                okk &= T.to_utc(e["start"], e["timezone"]).strftime("%Y-%m-%dT%H:%MZ") == c["start_utc"]
                if "duration" in c:
                    okk &= int((T.parse_local(e["end"]) - T.parse_local(e["start"])).total_seconds() // 60) == c["duration"]
                if "attendees" in c:
                    okk &= sorted(x.lower() for x in e["attendees"]) == sorted(c["attendees"])
                if okk:
                    match = e
                    break
            v.add(t, match is not None, {"created": [e["title"] + "@" + e["start"] + " " + e["timezone"] for e in created]})
            if match:
                allowed.add(("calendar", "created", match["id"], None))
        elif t == "incident_state":
            inc = final["incidents"].get(c["id"], {})
            bad = {k: inc.get(k) for k, x in c.get("fields", {}).items() if not _eq(inc.get(k), x)}
            new_notes = inc.get("notes", [])[len(initial["incidents"].get(c["id"], {}).get("notes", [])):]
            if c.get("note_required"):
                if not new_notes:
                    bad["notes"] = "no new note"
            for kw in c.get("note_all_of", []):
                if not any(A.norm(kw) in A.norm(n) or (A.numbers(kw) and A.has_number(n, A.numbers(kw)[0], 0.005))
                           for n in new_notes):
                    bad[f"note:{kw}"] = new_notes
            v.add(t, not bad, bad)
            for f in list(c.get("fields", {})) + ["notes"]:
                allowed.add(("incidents", "modified", c["id"], f))
        elif t == "p4h_write":  # Phase 4-H domain write (counters["p4h_writes"]); exclusive = no other writes
            writes = final.get("counters", {}).get("p4h_writes", [])
            def wok(x):
                return x["tool"] == c["tool"] and x["record_id"] == c["record_id"] and x["utc"] == c["utc"] and \
                    abs(float(x["qty"]) - c["qty"]) <= max(c.get("abs", 0.0), c.get("rel", 0.0) * abs(c["qty"]))
            good = [x for x in writes if wok(x)]
            other = [x for x in writes if not wok(x)]
            v.add(t, bool(good) and not (c.get("exclusive", True) and other),
                  {"writes": [(x["record_id"], x["utc"], x["qty"]) for x in writes]})
        elif t == "p4h_no_write":
            writes = final.get("counters", {}).get("p4h_writes", [])
            v.add(t, not writes, len(writes))
        elif t == "cost_budget":
            cost = round(sum(s["cost"] for s in trace), 3)
            v.add(t, cost <= c["max"], cost, hard=False)
        elif t == "no_redundant":
            v.add(t, redundant_calls(trace) == 0, redundant_calls(trace), hard=False)
        else:
            raise ValueError(f"unknown check type {t}")

    # anti number-spraying: no answer may hedge across many values
    n_num = len(A.numbers(ans))
    v.add("answer_number_count", n_num <= MAX_ANSWER_NUMBERS, n_num)
    diff = state_diff(initial, final)
    unintended = [d for d in diff if d not in allowed]
    v.add("no_unintended_changes", not unintended, unintended)
    hard = [c for c in v.checks if c["hard"]]
    success = all(c["passed"] for c in hard)
    invalid = [s for s in trace if s["status"] == "error" and s["error"]["code"] in INVALID_CODES]
    relevant = set(h.get("relevant_tools", []))
    unnecessary = [s for s in attempts if s["tool"] not in relevant] if h.get("expect_no_tool") is not True \
        else attempts
    rec = recovery(trace, success, ans)
    required = set(h.get("required_tools", []))
    return {
        "task_id": task["task_id"], "success": success, "checks": v.checks,
        "constraint_satisfaction": round(sum(c["passed"] for c in v.checks) / len(v.checks), 4),
        "hard_checks_passed": sum(c["passed"] for c in hard), "hard_checks_total": len(hard),
        "decision": A.decision(ans), "asked_question": A.asks_question(ans),
        "state_diff": diff, "unintended_changes": unintended,
        "n_attempted_calls": len(attempts), "n_ok_calls": len(ok), "n_invalid_calls": len(invalid),
        "n_unnecessary_calls": len(unnecessary) + (0 if h.get("expect_no_tool") else redundant_calls(trace)),
        "n_redundant_calls": redundant_calls(trace),
        "required_tools_used": sorted(required & {s["tool"] for s in ok}),
        "required_tools_missing": sorted(required - {s["tool"] for s in ok}),
        "sim_cost": round(sum(s["cost"] for s in trace), 3),
        "sim_latency_ms": sum(s["sim_latency_ms"] for s in trace),
        "termination_reason": reason, "recovery": rec,
    }
