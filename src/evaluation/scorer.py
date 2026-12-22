"""Custom tool-calling scorer.

`score_bfcl(sample, completion, ...)` scores one completion against a canonical BFCL sample and
returns:
  * `correct`          - BFCL-compatible verdict (independent re-implementation of the official AST
                          checker semantics; validated against the official scorer, see
                          reports/P1_scorer_validation.md). Deliberate differences:
                          (1) parallel calls use maximum bipartite matching (official: greedy);
                          (2) parse_mode="lenient" accepts whitespace/format variants the official
                              Qwen decoder rejects (parse_mode="bfcl" reproduces it).
  * per-call metrics    - tool selection, argument accuracy, hallucination, JSON/schema validity;
  * error taxonomy      - `error_flags` (all) and `primary_error` (one, by precedence).

Schema validity is computed against the offered tool's JSON Schema and is reported separately from
BFCL correctness (BFCL gold itself is not always schema-valid).
"""
from __future__ import annotations

import collections
import re
from typing import Any

from src.datasets.schema import _check_call as schema_check_call
from src.evaluation.parser import ParseResult, parse_tool_calls

# Error taxonomy: sub-reason -> reported category (P1 error-analysis categories).
CATEGORY_OF = {
    "truncated": "context_or_generation_truncation",
    "format_error": "output_formatting_error",
    "untagged_call": "output_formatting_error",
    "unnecessary_call": "unnecessary_tool_call",
    "missing_call": "missing_tool_call",
    "hallucinated_tool": "hallucinated_tool",
    "wrong_count": "parallel_call_error",
    "wrong_tool": "incorrect_tool_selection",
    "missing_required": "missing_required_argument",
    "type_error": "invalid_argument_type",
    "unexpected_param": "incorrect_argument_value",
    "missing_expected_param": "incorrect_argument_value",
    "wrong_value": "incorrect_argument_value",
}
PRECEDENCE = ["truncated", "format_error", "untagged_call", "unnecessary_call", "missing_call",
              "hallucinated_tool", "wrong_count", "wrong_tool", "missing_required", "type_error",
              "unexpected_param", "missing_expected_param", "wrong_value"]

_PY_TYPES = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list,
             "tuple": list, "dict": dict, "any": str}
_UNTAGGED = re.compile(r"\{\s*\"name\"\s*:\s*\"[^\"]+\"\s*,\s*\"(arguments|parameters)\"\s*:")


# --------------------------------------------------------------------- BFCL value semantics
def standardize(s: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _answer_type(options: list):
    for o in options:
        if o != "":
            return type(o)
    return None


def _type_ok(value, options, exp_type: str, items_type: str | None) -> tuple[bool, bool]:
    """Return (valid, is_variable) following BFCL's python type_checker."""
    exp = _PY_TYPES.get(exp_type, str)
    ans_t = _answer_type(options)
    is_variable = ans_t is not None and ans_t != exp
    if type(value) == exp:  # noqa: E721 - exact type match intended (bool is not int)
        if items_type is None:
            return True, is_variable
        nested = _PY_TYPES.get(items_type, str)
        for opt in options:
            if isinstance(opt, list):
                item_t = _answer_type(opt)
                if all(type(v) == nested or (item_t is not None and type(v) == item_t) for v in value):  # noqa: E721
                    return True, is_variable
            else:
                return True, is_variable  # BFCL: a non-list option leaves the flag True
        return False, is_variable
    if ans_t is not None and type(value) == ans_t:  # noqa: E721
        return True, True
    return False, is_variable


def _std(v):
    return standardize(v) if isinstance(v, str) else v


def _dict_ok(value: dict, options: list) -> bool:
    for opt in options:
        if opt == "" or not isinstance(opt, dict):
            continue
        ok = all(k in opt and _std(v) in [_std(o) for o in opt[k]] for k, v in value.items())
        ok = ok and all(k in value or "" in vals for k, vals in opt.items())
        if ok:
            return True
    return False


def _list_dict_ok(value: list, options: list) -> bool:
    for opt in options:
        if isinstance(opt, list) and len(opt) == len(value) and \
                all(isinstance(v, dict) and _dict_ok(v, [o]) for v, o in zip(value, opt)):
            return True
    return False


def check_call_bfcl(pred: dict, gold: dict, func_doc: dict | None) -> str | None:
    """None if `pred` matches the BFCL gold call {name: {param: options}}, else a sub-reason."""
    (gname, gparams), = gold.items()
    if pred["name"] != gname:
        return "wrong_tool"
    if func_doc is None:
        return "wrong_tool"
    params = func_doc.get("parameters", {})
    props = params.get("properties", {}) or {}
    args = pred["arguments"]
    for r in params.get("required", []) or []:
        if r not in args:
            return "missing_required"
    for p, value in args.items():
        if p not in props or p not in gparams:
            return "unexpected_param"
        spec = props[p]
        exp_type = spec.get("type", "any")
        items_type = (spec.get("items") or {}).get("type") if exp_type in ("array", "tuple") else None
        if exp_type == "float" and type(value) == int:  # noqa: E721 - BFCL int->float promotion
            value = float(value)
        options = gparams[p]
        ok, is_var = _type_ok(value, options, exp_type, items_type)
        if not ok:
            return "type_error"
        exp = _PY_TYPES.get(exp_type, str)
        if not is_var:
            if exp is dict:
                if not _dict_ok(value, options):
                    return "wrong_value"
                continue
            if exp is list and items_type == "dict":
                if not _list_dict_ok(value, options):
                    return "wrong_value"
                continue
            if exp is str:
                if standardize(value) not in [standardize(o) for o in options if isinstance(o, str)]:
                    return "wrong_value"
                continue
            if exp is list:
                std_v = [_std(x) for x in value]
                # BFCL list_checker iterates each option; the omit marker "" therefore becomes []
                # so an empty list is accepted wherever the parameter is omittable (replicated).
                std_opts = [[_std(x) for x in o] for o in options if isinstance(o, list)]
                std_opts += [[] for o in options if o == ""]
                if std_v not in std_opts:
                    return "wrong_value"
                continue
        if value not in options:
            return "wrong_value"
    for p, options in gparams.items():
        if p not in args and "" not in options:
            return "missing_expected_param"
    return None


def _max_matching(n_left: int, n_right: int, edge) -> list[tuple[int, int]]:
    match_r: dict[int, int] = {}

    def augment(u, seen):
        for v in range(n_right):
            if v not in seen and edge(u, v):
                seen.add(v)
                if v not in match_r or augment(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    for u in range(n_left):
        augment(u, set())
    return [(u, v) for v, u in match_r.items()]


# --------------------------------------------------------------------------- main entry
def score_bfcl(sample: dict, completion: str, finish_reason: str | None = None,
               parse_mode: str = "lenient") -> dict:
    meta = sample["metadata"]
    cat = meta["category"]
    gold: list[dict] = meta.get("bfcl_ground_truth") or []
    docs = {f["name"]: f for f in meta["bfcl_function"]}
    offered = {t["name"]: t for t in sample["tools"]}
    pr: ParseResult = parse_tool_calls(completion, parse_mode)
    calls = pr.calls
    flags: set[str] = set()
    truncated = finish_reason == "length"
    if truncated:
        flags.add("truncated")
    if pr.errors or pr.decode_failed:
        flags.add("format_error")
    if not pr.n_blocks and _UNTAGGED.search(completion):
        flags.add("untagged_call")
    hallucinated = [c for c in calls if c["name"] not in offered]
    if hallucinated:
        flags.add("hallucinated_tool")
    schema_valid = [not schema_check_call(c, offered, "call") for c in calls]

    out: dict[str, Any] = {
        "sample_id": sample["sample_id"], "category": cat, "task_type": sample["task_type"],
        "n_blocks": pr.n_blocks, "n_calls": len(calls), "parse_errors": pr.errors,
        "parse_flags": sorted(set(pr.flags)), "truncated": truncated,
        "n_hallucinated": len(hallucinated), "n_schema_valid": sum(schema_valid),
        "pred_calls": calls,
    }

    if sample["task_type"] == "no_tool":
        correct = len(calls) == 0
        if not correct:
            flags.add("unnecessary_call")
        out.update(correct=correct, no_tool_correct=correct, needs_call=False)
    else:
        n_gold = len(gold)
        out["needs_call"] = True
        out["n_gold_calls"] = n_gold
        if not calls:
            flags.add("missing_call")
        gold_names = collections.Counter(next(iter(g)) for g in gold)
        pred_names = collections.Counter(c["name"] for c in calls)
        out["tool_selection_correct"] = gold_names == pred_names
        # per-gold-call verdicts with maximum matching
        reasons = [[check_call_bfcl(calls[j], gold[i], docs.get(next(iter(gold[i]))))
                    for j in range(len(calls))] for i in range(n_gold)]
        full = _max_matching(n_gold, len(calls), lambda i, j: reasons[i][j] is None)
        name_match = _max_matching(n_gold, len(calls),
                                   lambda i, j: calls[j]["name"] == next(iter(gold[i])))
        out["n_calls_fully_correct"] = len(full)
        out["n_calls_name_matched"] = len(name_match)
        count_ok = len(calls) == n_gold
        if calls and not count_ok:
            flags.add("wrong_count")
        correct = count_ok and len(full) == n_gold
        if not correct and calls:
            if count_ok and not out["tool_selection_correct"] and not hallucinated:
                flags.add("wrong_tool")
            # argument-level reasons on name-matched pairs that are not fully correct
            for i, j in name_match:
                r = reasons[i][j]
                if r is not None and (i, j) not in full:
                    flags.add(r)
        out["correct"] = correct
    out["error_flags"] = sorted(flags)
    primary = next((f for f in PRECEDENCE if f in flags), None) if not out["correct"] else None
    if not out["correct"] and primary is None:
        primary = "wrong_value"  # e.g. greedy/ordering edge cases; should be rare
    out["primary_error"] = primary
    out["error_category"] = CATEGORY_OF.get(primary) if primary else None
    return out


# ----------------------------------------------------------------------------- aggregation
def aggregate(rows: list[dict]) -> dict:
    def block(rs: list[dict]) -> dict:
        call_rs = [r for r in rs if r["needs_call"]]
        nt_rs = [r for r in rs if not r["needs_call"]]
        n_calls = sum(r["n_calls"] for r in rs)
        n_blocks = sum(r["n_blocks"] for r in rs)
        n_named = sum(r.get("n_calls_name_matched", 0) for r in call_rs)
        d = {
            "n": len(rs),
            "accuracy": _mean(r["correct"] for r in rs),
            "joint_accuracy": _mean(r["correct"] for r in call_rs),
            "tool_selection_accuracy": _mean(r["tool_selection_correct"] for r in call_rs),
            "argument_accuracy": (sum(r.get("n_calls_fully_correct", 0) for r in call_rs) / n_named)
            if n_named else None,
            "no_tool_accuracy": _mean(r["correct"] for r in nt_rs),
            "missed_call_rate": _mean(r["n_calls"] == 0 for r in call_rs),
            "hallucination_rate": (sum(r["n_hallucinated"] for r in rs) / n_calls) if n_calls else None,
            "json_validity": (1 - sum(len(r["parse_errors"]) for r in rs) / n_blocks) if n_blocks else None,
            "schema_validity": (sum(r["n_schema_valid"] for r in rs) / n_calls) if n_calls else None,
            "missing_required_rate": _mean("missing_required" in r["error_flags"] for r in call_rs),
            "invalid_type_rate": _mean("type_error" in r["error_flags"] for r in call_rs),
            "truncation_rate": _mean(r["truncated"] for r in rs),
            "parse_failure_rate": _mean(bool(r["parse_errors"]) for r in rs),
            "avg_tool_calls": _mean(r["n_calls"] for r in rs),
            "error_categories": dict(collections.Counter(r["error_category"] for r in rs
                                                         if r["error_category"]).most_common()),
        }
        return d

    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    cats = {c: block(rs) for c, rs in sorted(by_cat.items())}
    overall = block(rows)
    overall["macro_accuracy_over_categories"] = _mean(c["accuracy"] for c in cats.values())
    return {"overall": overall, "per_category": cats}


def _mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None
