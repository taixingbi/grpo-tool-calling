"""Phase 4-H semantic-argument and clarification metrics (independent of the task validator).

The environment validator decides task SUCCESS from final state / answer checks. This module separately scores
the ARGUMENTS of the key calls against hidden["semantic"] (acceptable tool + effective-argument sets written by
the task generator), so "the right call with the right meaning" is measured apart from "the answer passed".

Per episode:
  semantic_ok            tasks with a semantic spec: some executed call (schema-valid) matches an acceptable spec
                         (string args case-insensitive; numeric args within the spec tolerance; forbidden optional
                         arguments absent). With semantic_all, every spec must be matched by some call.
  required_complete      share of the episode's calls whose required arguments are all present (raw arguments)
  schema_valid           share of the episode's calls the environment accepted (no INVALID_* code)
  invented_filter        a call to a spec'd search/aggregate tool adds a filter argument (person, state, date bound)
                         that no acceptable spec contains
  fabricated_id          some identifier-like argument value appears neither in the prompt nor in an earlier tool result
  clarified              final decision is a clarification (A.decision) with no tool call
"""
from __future__ import annotations

import json

from src.environment import answer as A
from src.environment.p4h_tools import DOMAINS
from src.environment.tools import ALL_TOOLS
from src.environment.validators import INVALID_CODES

ID_ARGS = {"email_id", "incident_id", "tracking_number", "report_id"} | {D["rec_id"] for D in DOMAINS.values()} | \
    {D["person_id"] for D in DOMAINS.values()}
FILTER_ARGS = {tool: {D["person_id"], D["state_arg"], D["from_arg"], D["to_arg"]} for D in DOMAINS.values()
               for tool in (D["search_tool"],)}
FILTER_ARGS.update({D["stats_tool"]: {D["s_state"]} for D in DOMAINS.values()})


def _eff(tool, args):
    t = ALL_TOOLS.get(tool)
    out = dict(args or {})
    if t:
        for k, sp in t.parameters.get("properties", {}).items():
            if k not in out and "default" in sp:
                out[k] = sp["default"]
    return out


def _val_eq(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    try:
        fa, fb = float(a), float(b)
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            return abs(fa - fb) <= max(tol * abs(fb), 1e-9) + (0.051 if tol else 0.0)
    except (TypeError, ValueError):
        pass
    return str(a).strip().lower() == str(b).strip().lower()


def call_matches(spec: dict, tool: str, raw_args: dict) -> bool:
    if tool != spec["tool"]:
        return False
    raw_args = raw_args if isinstance(raw_args, dict) else {}
    eff = _eff(tool, raw_args)
    for k, v in spec["args"].items():
        if k not in eff or not _val_eq(eff[k], v, spec.get("tol", {}).get(k, 0.0)):
            return False
    return not any(k in raw_args for k in spec.get("forbid", []))


def oracle_semantic_ok(task) -> bool:
    specs = task["hidden"].get("semantic")
    if not specs:
        return True
    steps = task["hidden"]["oracle"]["steps"]
    hits = [any(call_matches(sp, s["tool"], s["arguments"]) for s in steps) for sp in specs]
    return all(hits) if task["hidden"].get("semantic_all") else any(hits)


def _attempts(ep):
    return [s for s in ep["trace"] if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]


def episode(task, ep) -> dict:
    h = task["hidden"]
    att = _attempts(ep)
    valid = [s for s in att if not (s["status"] == "error" and s["error"]["code"] in INVALID_CODES)]
    out = {"n_calls": len(att)}
    specs = h.get("semantic")
    if specs:
        hits = [any(call_matches(sp, s["tool"], s.get("arguments") or {}) for s in valid) for sp in specs]
        out["semantic_ok"] = all(hits) if h.get("semantic_all") else any(hits)
        spec_tools = {sp["tool"] for sp in specs}
        allowed = {k for sp in specs for k in sp["args"]}
        out["invented_filter"] = any(k in FILTER_ARGS.get(s["tool"], ()) and k not in allowed
                                     for s in att if s["tool"] in spec_tools for k in (s.get("arguments") or {}))
    req_ok = n_req = 0
    for s in att:
        t = ALL_TOOLS.get(s["tool"]) if isinstance(s["tool"], str) else None
        if not t:
            continue
        n_req += 1
        raw = s.get("arguments") if isinstance(s.get("arguments"), dict) else {}
        req_ok += all(r in raw for r in t.parameters.get("required", []))
    out["required_complete"] = (req_ok, n_req)
    out["schema_valid"] = (len(valid), len(att))
    # fabricated identifiers: id-like argument values never observed
    msgs = ep.get("messages") or []
    prompt = next((m["content"] for m in msgs if m["role"] == "user"), task["prompt"])
    seen = prompt.lower()
    tool_out = iter([m["content"] for m in msgs if m["role"] == "tool"])
    fab = False
    for s in att:
        raw = s.get("arguments") if isinstance(s.get("arguments"), dict) else {}
        for k, v in raw.items():
            if k in ID_ARGS and isinstance(v, str) and v.strip() and v.strip().lower() not in seen:
                fab = True
        seen += " " + str(next(tool_out, "")).lower()
    out["fabricated_id"] = fab
    dec = A.decision(ep.get("final_answer"), len(att))
    out["clarified"] = dec == "clarify" and not att
    out["decision"] = dec
    # POST-HOC (found after the P4-H confirm results, reported separately; the registered metric above is unchanged):
    # the environment validator's clarification criterion is A.asks_question (a question anywhere, e.g.
    # "Which ticket is it? Please give me its id."), whereas A.decision requires the text to END with "?" or match
    # the CLARIFY phrases. `clarified_v` uses the validator's criterion.
    out["clarified_v"] = A.asks_question(ep.get("final_answer")) and not att
    return out


def ratio(pairs):
    k = sum(a for a, _ in pairs)
    n = sum(b for _, b in pairs)
    return round(k / n, 4) if n else None


def summarize(rows, tasks) -> dict:
    """Aggregate P4-H metrics over episodes (all values are shares in [0, 1])."""
    E = [(tasks[r["task_id"]], r, episode(tasks[r["task_id"]], r)) for r in rows]
    spec = [(t, r, e) for t, r, e in E if "semantic_ok" in e]
    tool_tasks = [(t, r, e) for t, r, e in E if t["hidden"]["expected_decision"] == "tool"]
    full_info = [(t, r, e) for t, r, e in tool_tasks]
    clar = [(t, r, e) for t, r, e in E if t["hidden"]["expected_decision"] == "clarify"]
    notool = [(t, r, e) for t, r, e in E if t["hidden"]["tool_need"] == "none" and t["hidden"]["expected_decision"] != "clarify"]

    def m(xs, f):
        return round(sum(f(x) for x in xs) / len(xs), 4) if xs else None
    rec = m(clar, lambda x: x[2]["clarified"])
    unn = m(full_info, lambda x: x[2]["decision"] == "clarify" and x[2]["n_calls"] == 0)
    out = {
        "n": len(E), "success": m(E, lambda x: x[1]["validation"]["success"]),
        "semantic_arg_accuracy": m(spec, lambda x: x[2]["semantic_ok"]), "n_semantic": len(spec),
        "required_arg_completeness": ratio([x[2]["required_complete"] for x in E]),
        "schema_validity": ratio([x[2]["schema_valid"] for x in E]),
        "invented_filter_rate": m(spec, lambda x: x[2]["invented_filter"]),
        "fabricated_id_rate": m(tool_tasks, lambda x: x[2]["fabricated_id"]),
        "clarify_recall": rec, "unnecessary_clarification": unn,
        "clarification_accuracy": round((rec + (1 - unn)) / 2, 4) if rec is not None and unn is not None else None,
        "posthoc_clarify_recall_v": (rv := m(clar, lambda x: x[2]["clarified_v"])),
        "posthoc_unnecessary_clarification_v": (uv := m(full_info, lambda x: x[2]["clarified_v"])),
        "posthoc_clarification_accuracy_v": round((rv + (1 - uv)) / 2, 4) if rv is not None and uv is not None else None,
        "final_answer_given_semantic_ok": m([x for x in spec if x[2]["semantic_ok"]], lambda x: x[1]["validation"]["success"]),
        "no_tool_unnecessary_call": m(notool, lambda x: x[2]["n_calls"] > 0),
        "by_family_success": {},
        "by_family_semantic": {},
    }
    fams = sorted({t["family"] for t, _, _ in E})
    for f in fams:
        xs = [x for x in E if x[0]["family"] == f]
        out["by_family_success"][f] = m(xs, lambda x: x[1]["validation"]["success"])
        ys = [x for x in xs if "semantic_ok" in x[2]]
        if ys:
            out["by_family_semantic"][f] = m(ys, lambda x: x[2]["semantic_ok"])
    return out


def per_task(rows, tasks, key) -> dict:
    """task_id -> 0/1 for paired comparisons (key: success | semantic_ok | clarify_correct)."""
    out = {}
    for r in rows:
        t = tasks[r["task_id"]]
        if key == "success":
            out[r["task_id"]] = int(r["validation"]["success"])
            continue
        e = episode(t, r)
        if key == "semantic_ok":
            if "semantic_ok" in e:
                out[r["task_id"]] = int(e["semantic_ok"])
        elif key == "clarify_correct":
            if t["hidden"]["expected_decision"] == "clarify":
                out[r["task_id"]] = int(e["clarified"])
            elif t["hidden"]["expected_decision"] == "tool":
                out[r["task_id"]] = int(not (e["decision"] == "clarify" and e["n_calls"] == 0))
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(summarize([json.loads(l) for l in open(sys.argv[1])],
                               {(t := json.loads(l))["task_id"]: t for l in open(sys.argv[2])}), indent=1))
