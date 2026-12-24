"""Phase 4-H P4H-A: CPU-only semantic failure analysis of existing traces (no inference).

Inputs (already-generated rollouts; nothing new is run):
  P4-F final window  results/p4f_runs/w2/<m>_confirm[plain].jsonl   m in base, e2, d020, s20w, t3s43   (P4-F confirm, 402)
  P4-G window        results/p4g_runs/w1/<m>_c0_{dev,confirm}.jsonl  m in s20w, t3s43                    (P4-G, 192 / 288)
The hidden task spec (reference paths, checks) is used ONLY as an offline labeler.

Schema validity vs semantic correctness are separated: a call is *schema-valid* when the environment accepted
its arguments (no INVALID_* error); it is *semantically correct* when, in addition, every non-free-text
argument equals the matching reference step (best of oracle + alternatives) and no value-bearing optional
argument is invented.

Episode-level semantic labels (multi-label; computed on every episode, reported on failed episodes and on all):
  missing_required_args        a reference tool was called with a required argument missing (schema error)
  missing_semantic_optional    a reference step's optional, value-bearing argument (e.g. timezone) was omitted
  invented_optional            a value-bearing optional argument absent from every reference path was added
  incorrect_arg_value          another non-free argument differs from the reference
  date_timezone                a date / time / time-zone argument differs or is missing
  aggregation                  an aggregation / window argument differs
  fabricated_identifier        an identifier argument whose value appears neither in the prompt nor in any earlier tool result
  intermediate_result_misuse   a dependent call's identifier/value differs from the reference although the right value was
                               already present in an earlier tool result
  guessed_instead_of_asking    a clarification task answered or acted on without asking
  unnecessary_clarification    a task with all information present answered with a clarifying question
  read_write_confusion         a required write was never attempted (reads only), or a write was made where none was expected
  final_answer_construction    every reference step achieved (state COMPLETE) but an answer check failed
Primary label of a failed episode = the first label in the order above that applies, else "non_semantic"
(e.g. repeats, budget exhaustion, refusals, tool selection) -> see the P4-G taxonomy for those.
Output: results/P4H_failure_analysis.json (aggregates only).
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p3_evaluate import attempts  # noqa: E402
from scripts.p4g_root_cause import paths, state_after  # noqa: E402
from src.environment import answer as A  # noqa: E402
from src.environment.tools import ALL_TOOLS  # noqa: E402
from src.environment.validators import INVALID_CODES  # noqa: E402

TEXT_ARGS = {"query", "note", "title", "text", "body", "expression", "location", "contains", "sender", "tag", "reason",
             "message", "description", "summary", "subject"}
LABELS = ["missing_required_args", "missing_semantic_optional", "invented_optional", "incorrect_arg_value", "date_timezone",
          "aggregation", "fabricated_identifier", "intermediate_result_misuse", "guessed_instead_of_asking",
          "unnecessary_clarification", "read_write_confusion", "final_answer_construction"]
PRIMARY_ORDER = ["guessed_instead_of_asking", "unnecessary_clarification", "fabricated_identifier", "missing_required_args",
                 "read_write_confusion", "intermediate_result_misuse", "date_timezone", "aggregation",
                 "missing_semantic_optional", "invented_optional", "incorrect_arg_value", "final_answer_construction"]
DATE_RE = re.compile(r"date|time|after|before|start|end|timezone|year|day|from_|to_", re.I)
AGG_RE = re.compile(r"agg|window|stat|metric", re.I)
UNSET = object()


def tool_def(name):
    return ALL_TOOLS.get(name)


def is_id_arg(name):
    return name.endswith("_id") or name in {"tracking_number", "id", "order_id", "ticket_id", "customer_id", "employee_id"}


def schema(name):
    t = tool_def(name)
    if not t:
        return {}, set()
    p = t.parameters
    return p.get("properties", {}), set(p.get("required", []))


def norm_val(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, list):
        return json.dumps(sorted(str(x).lower() for x in v))
    return str(v).strip().lower()


def eff_args(tool, args):
    props, _ = schema(tool)
    out = dict(args or {})
    for k, sp in props.items():
        if k not in out and "default" in sp:
            out[k] = sp["default"]
    return out


def compare(step, call):
    """Return per-argument problems of a (schema-valid) call against a reference step."""
    props, req = schema(step["tool"])
    ref, got = eff_args(step["tool"], step["arguments"]), eff_args(call["tool"], call.get("arguments") or {})
    raw = call.get("arguments") or {}
    probs = []
    for k in set(ref) | set(got):
        if k in TEXT_ARGS:
            continue
        r, g = ref.get(k, UNSET), got.get(k, UNSET)
        if r is not UNSET and g is not UNSET and norm_val(r) == norm_val(g):
            continue
        if r is UNSET:
            if k in raw and "default" not in props.get(k, {}):
                probs.append(("invented", k))
            elif k in raw:
                probs.append(("value", k))
            continue
        if g is UNSET or k not in raw and k not in step["arguments"]:
            probs.append(("missing_opt" if k not in req else "missing_req", k))
            continue
        if k not in raw and k in step["arguments"] and k not in req:
            probs.append(("missing_opt", k))
            continue
        probs.append(("value", k))
    return probs


def episode_labels(task, ep):
    h = task["hidden"]
    att = attempts(ep)
    labels = set()
    exp = h["expected_decision"]
    dec = ep["validation"].get("decision") or A.decision(ep.get("final_answer"), len(att))
    if exp == "clarify":
        if dec != "clarify":
            labels.add("guessed_instead_of_asking")
        return labels, []
    if exp in ("tool", "answer") and dec == "clarify" and not ep["validation"]["success"]:
        labels.add("unnecessary_clarification")
    if exp != "tool":
        return labels, []
    # observed context: prompt + tool outputs so far (for fabrication / grounding)
    msgs = ep.get("messages") or []
    prompt = next((m["content"] for m in msgs if m["role"] == "user"), task["prompt"])
    tool_txt = []
    best_path, best_score = None, -1
    for p in paths(task):
        sc = sum(any(c["tool"] == s["tool"] for c in att) for s in p)
        if sc > best_score:
            best_path, best_score = p, sc
    ref_steps = best_path or []
    ref_by_tool = collections.defaultdict(list)
    for s in ref_steps:
        ref_by_tool[s["tool"]].append(s)
    all_ref_args = collections.defaultdict(set)
    for p in paths(task):
        for s in p:
            all_ref_args[s["tool"]] |= set(s["arguments"])
    call_rows = []
    out_k = 0
    tool_msgs = [m["content"] for m in msgs if m["role"] == "tool"]
    for i, c in enumerate(att):
        props, req = schema(c["tool"])
        code = (c.get("error") or {}).get("code") if c["status"] == "error" else None
        valid = code not in INVALID_CODES
        raw = c.get("arguments") or {}
        if c["tool"] in ref_by_tool:
            if not valid and any(r not in raw for r in req):
                labels.add("missing_required_args")
            sem_ok = None
            if valid:
                cands = [compare(s, c) for s in ref_by_tool[c["tool"]]]
                probs = min(cands, key=len)
                sem_ok = not probs
                for kind, k in probs:
                    if kind == "invented" and k not in all_ref_args[c["tool"]]:
                        labels.add("invented_optional")
                    elif kind == "missing_opt":
                        labels.add("missing_semantic_optional")
                        if DATE_RE.search(k):
                            labels.add("date_timezone")
                    elif kind == "missing_req":
                        labels.add("missing_required_args")
                    elif kind == "value":
                        if is_id_arg(k):
                            ctx = prompt + " " + " ".join(tool_txt)
                            v = str(raw.get(k, ""))
                            if v and v.lower() not in ctx.lower():
                                labels.add("fabricated_identifier")
                            else:
                                refv = [str(s["arguments"].get(k, "")) for s in ref_by_tool[c["tool"]]]
                                if any(rv and rv.lower() in " ".join(tool_txt).lower() for rv in refv):
                                    labels.add("intermediate_result_misuse")
                                else:
                                    labels.add("incorrect_arg_value")
                        elif DATE_RE.search(k):
                            labels.add("date_timezone")
                        elif AGG_RE.search(k):
                            labels.add("aggregation")
                        else:
                            refv = [str(s["arguments"].get(k, "")) for s in ref_by_tool[c["tool"]]]
                            if i > 0 and any(rv and rv.lower() in " ".join(tool_txt).lower() for rv in refv):
                                labels.add("intermediate_result_misuse")
                            else:
                                labels.add("incorrect_arg_value")
            call_rows.append({"tool": c["tool"], "valid": valid, "semantic_ok": sem_ok})
        else:
            # identifier fabrication on non-reference tools too
            for k, v in raw.items():
                if is_id_arg(k) and valid is not None:
                    ctx = prompt + " " + " ".join(tool_txt)
                    if str(v).lower() not in ctx.lower():
                        labels.add("fabricated_identifier")
            call_rows.append({"tool": c["tool"], "valid": valid, "semantic_ok": None})
        if c["status"] == "ok" and out_k < len(tool_msgs):
            tool_txt.append(tool_msgs[out_k])
        if out_k < len(tool_msgs):
            out_k += 1
    writes_ref = {s["tool"] for s in ref_steps if tool_def(s["tool"]) and not tool_def(s["tool"]).read_only}
    writes_got = {c["tool"] for c in att if tool_def(c["tool"]) and not tool_def(c["tool"]).read_only}
    if writes_ref and not writes_got and att:
        labels.add("read_write_confusion")
    if writes_got and not any(tool_def(s["tool"]) and not tool_def(s["tool"]).read_only for p in paths(task) for s in p):
        labels.add("read_write_confusion")
    ok = [s for s in att if s["status"] == "ok"]
    if not ep["validation"]["success"] and state_after(task, ok, any_status=True) == "COMPLETE" \
            and ep["termination_reason"] == "final_answer":
        failed = {c["name"] for c in ep["validation"]["checks"] if c["hard"] and not c["passed"]}
        if failed & {"answer_text", "answer_number", "answer_time", "answer_regex", "answer_not_text", "answer_not_regex",
                     "answer_matches_result", "no_fabricated_number", "acknowledge_failure"}:
            labels.add("final_answer_construction")
    return labels, call_rows


def primary(labels):
    return next((x for x in PRIMARY_ORDER if x in labels), "non_semantic")


SOURCES = [  # (distribution, model, rollout path, task file)
    *[("p4f_confirm_env", m, f"results/p4f_runs/w2/{m}_confirm.jsonl", "data/processed/p4f/confirm_tasks.jsonl")
      for m in ("base", "e2", "d020", "s20w", "t3s43")],
    *[("p4f_confirm_plain", m, f"results/p4f_runs/w2/{m}_confirmplain.jsonl", "data/processed/p4f/confirm_tasks.jsonl")
      for m in ("base", "e2", "d020", "s20w", "t3s43")],
    *[(f"p4g_{s}", m, f"results/p4g_runs/w1/{m}_c0_{s}.jsonl", f"data/processed/p4g/{s}_tasks.jsonl")
      for s in ("dev", "confirm") for m in ("s20w", "t3s43")],
]


def analyse(src_list=SOURCES):
    out = {"labels": LABELS, "primary_order": PRIMARY_ORDER, "by_source": {}, "by_family": {}, "by_tool": {},
           "x2_erratum": {}, "notes": __doc__.split("\n\n")[0]}
    task_cache = {}
    for dist, m, rp, tp in src_list:
        p = ROOT / rp
        if not p.exists():
            continue
        if tp not in task_cache:
            task_cache[tp] = {(t := json.loads(l))["task_id"]: t for l in open(ROOT / tp)}
        tasks = task_cache[tp]
        rows = [json.loads(l) for l in open(p)]
        lab_fail, lab_all, prim = collections.Counter(), collections.Counter(), collections.Counter()
        fam = collections.defaultdict(collections.Counter)
        tool = collections.defaultdict(collections.Counter)
        n_fail = 0
        tz = collections.Counter()
        for ep in rows:
            t = tasks[ep["task_id"]]
            labels, calls = episode_labels(t, ep)
            lab_all.update(labels)
            for c in calls:
                tool[c["tool"]]["calls"] += 1
                tool[c["tool"]]["schema_valid"] += c["valid"]
                if c["semantic_ok"] is not None:
                    tool[c["tool"]]["ref_valid_calls"] += 1
                    tool[c["tool"]]["semantic_ok"] += c["semantic_ok"]
            if not ep["validation"]["success"]:
                n_fail += 1
                lab_fail.update(labels)
                pr = primary(labels)
                prim[pr] += 1
                fam[t["family"]][pr] += 1
            if t["family"] == "X2_timezone_event":
                tz["n"] += 1
                tz["success"] += ep["validation"]["success"]
                cc = [s for s in attempts(ep) if s["tool"] == "create_calendar_event"]
                tz["created_event"] += bool(cc)
                tz["timezone_arg_given"] += any((s.get("arguments") or {}).get("timezone") for s in cc)
                tz["timezone_arg_omitted"] += bool(cc) and not any((s.get("arguments") or {}).get("timezone") for s in cc)
                tz["called_convert_timezone"] += any(s["tool"] == "convert_timezone" for s in attempts(ep))
        key = f"{dist}:{m}"
        calls_all = sum(v["calls"] for v in tool.values())
        valid_all = sum(v["schema_valid"] for v in tool.values())
        refv = sum(v["ref_valid_calls"] for v in tool.values())
        semok = sum(v["semantic_ok"] for v in tool.values())
        out["by_source"][key] = {
            "distribution": dist, "model": m, "n": len(rows), "failed": n_fail,
            "success_rate": round(1 - n_fail / len(rows), 4),
            "schema_valid_rate": round(valid_all / calls_all, 4) if calls_all else None,
            "semantic_ok_rate_of_valid_reference_calls": round(semok / refv, 4) if refv else None,
            "n_calls": calls_all, "n_valid_reference_calls": refv,
            "primary_of_failed": dict(prim.most_common()),
            "labels_on_failed": {x: lab_fail.get(x, 0) for x in LABELS},
            "labels_on_all": {x: lab_all.get(x, 0) for x in LABELS}}
        out["by_family"][key] = {f: dict(c) for f, c in sorted(fam.items())}
        out["by_tool"][key] = {k: {**v, "schema_valid_rate": round(v["schema_valid"] / v["calls"], 3) if v["calls"] else None,
                                   "semantic_ok_rate": round(v["semantic_ok"] / v["ref_valid_calls"], 3) if v["ref_valid_calls"] else None}
                               for k, v in sorted(tool.items())}
        if tz:
            out["x2_erratum"][key] = dict(tz)
    return out


def main() -> int:
    out = analyse()
    (ROOT / "results/P4H_failure_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["by_source"].items():
        print(f"{k:30s} n={v['n']} fail={v['failed']} valid={v['schema_valid_rate']} sem={v['semantic_ok_rate_of_valid_reference_calls']}",
              {a: b for a, b in v["primary_of_failed"].items()})
    for k, v in out["x2_erratum"].items():
        print("X2", k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
