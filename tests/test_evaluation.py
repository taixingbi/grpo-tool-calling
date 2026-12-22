import json

import pytest

from src.datasets.adapters import bfcl_to_sample
from src.evaluation.parser import parse_tool_calls
from src.evaluation.scorer import aggregate, check_call_bfcl, score_bfcl, standardize


def tc(name, args, nl=True):
    body = json.dumps({"name": name, "arguments": args})
    return f"<tool_call>\n{body}\n</tool_call>" if nl else f"<tool_call>{body}</tool_call>"


# ------------------------------------------------------------------------------ parser
def test_parse_multiple_calls_and_text():
    r = parse_tool_calls("Sure.\n" + tc("f", {"a": 1}) + "\n" + tc("g", {}))
    assert [c["name"] for c in r.calls] == ["f", "g"] and r.format_ok and r.text == "Sure."


def test_parse_lenient_variants_flagged():
    r = parse_tool_calls(tc("f", {"a": 1}, nl=False))
    assert r.calls and "nonstandard_whitespace" in r.flags
    r = parse_tool_calls('<tool_call>\n{"name": "f", "arguments": "{\\"a\\": 1}"}\n</tool_call>')
    assert r.calls[0]["arguments"] == {"a": 1} and "arguments_as_string" in r.flags
    r = parse_tool_calls('<tool_call>\n{"name": "f", "arguments": {"a": 1}}')
    assert r.calls and "unclosed_block" in r.flags


def test_parse_errors_recorded_not_dropped():
    r = parse_tool_calls('<tool_call>\n{"name": "f", "arguments": {\n</tool_call>')
    assert r.n_blocks == 1 and not r.calls and r.errors == ["invalid_json"]


@pytest.mark.parametrize("text", ["<tool_call>", "<tool_call>\n\n", "<tool_call>\n</tool_call>"])
def test_parse_empty_blocks(text):
    r = parse_tool_calls(text)
    assert not r.calls and r.errors == ["empty_block"]


def test_parse_bfcl_mode_replicates_official():
    assert parse_tool_calls(tc("f", {}, nl=False), mode="bfcl").calls == []
    bad = '<tool_call>\n{"name": "f", "arguments": "{}"}\n</tool_call>'
    r = parse_tool_calls(bad, mode="bfcl")
    assert r.decode_failed and r.calls == []
    r = parse_tool_calls('<tool_call>\n{bad\n</tool_call>\n' + tc("g", {}), mode="bfcl")
    assert [c["name"] for c in r.calls] == ["g"]    # bad JSON block dropped, like BFCL


# ------------------------------------------------------------------------------ scorer
DOC = {"name": "f", "parameters": {"type": "dict", "required": ["a"], "properties": {
    "a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "float"},
    "d": {"type": "array", "items": {"type": "string"}}, "e": {"type": "dict", "properties": {}}}}}


@pytest.mark.parametrize("args,expect", [
    ({"a": 1}, None),
    ({"a": 1, "b": "New  York."}, None),                 # standardized string match
    ({"a": 1, "c": 2}, None),                           # int -> float promotion
    ({"a": True}, "type_error"),                         # bool is not int
    ({"a": 2}, "wrong_value"),
    ({}, "missing_required"),
    ({"a": 1, "z": 0}, "unexpected_param"),
    ({"a": 1, "d": []}, None),                           # "" option makes [] acceptable (BFCL quirk)
    ({"a": 1, "d": ["X"]}, None),
    ({"a": 1, "e": {"k": "V"}}, None),
    ({"a": 1, "e": {"k": "w"}}, "wrong_value"),
])
def test_check_call_bfcl(args, expect):
    gold = {"f": {"a": [1], "b": ["new york", ""], "c": [2.0, ""], "d": [["x"], ""],
                  "e": [{"k": ["v"]}, ""]}}
    assert check_call_bfcl({"name": "f", "arguments": args}, gold, DOC) == expect


def test_missing_expected_param():
    gold = {"f": {"a": [1], "b": ["x"]}}       # b expected (no "" option) though not required
    assert check_call_bfcl({"name": "f", "arguments": {"a": 1}}, gold, DOC) == "missing_expected_param"


def test_standardize():
    assert standardize("April 1, 2024") == standardize("april 1,2024") == "april12024"


def _sample(cat="parallel", n=2):
    q = {"id": "p_0", "question": [[{"role": "user", "content": "u"}]], "function": [DOC]}
    a = {"id": "p_0", "ground_truth": [{"f": {"a": [i + 1]}} for i in range(n)]}
    return bfcl_to_sample(q, a, cat)


def test_parallel_unordered_and_counts():
    s = _sample()
    ok = tc("f", {"a": 2}) + "\n" + tc("f", {"a": 1})
    r = score_bfcl(s, ok)
    assert r["correct"] and r["tool_selection_correct"] and r["n_calls_fully_correct"] == 2
    r = score_bfcl(s, tc("f", {"a": 1}))
    assert not r["correct"] and r["primary_error"] == "wrong_count"
    assert r["error_category"] == "parallel_call_error"


def test_error_precedence_and_categories():
    s = _sample("simple_python", 1)
    assert score_bfcl(s, "no call here")["error_category"] == "missing_tool_call"
    assert score_bfcl(s, tc("nope", {"a": 1}))["error_category"] == "hallucinated_tool"
    assert score_bfcl(s, tc("f", {"a": 1}), finish_reason="length")["error_category"] is None  # correct wins
    r = score_bfcl(s, '<tool_call>\n{"name": "f", "arguments": {"a": 1', finish_reason="length")
    assert r["error_category"] == "context_or_generation_truncation"
    assert score_bfcl(s, json.dumps({"name": "f", "arguments": {"a": 1}}))["error_category"] == "output_formatting_error"


def test_irrelevance_and_aggregate():
    q = {"id": "irrelevance_0", "question": [[{"role": "user", "content": "u"}]], "function": [DOC]}
    s = bfcl_to_sample(q, None, "irrelevance")
    good, bad = score_bfcl(s, "I cannot help."), score_bfcl(s, tc("f", {"a": 1}))
    assert good["correct"] and not bad["correct"] and bad["error_category"] == "unnecessary_tool_call"
    agg = aggregate([good, bad, score_bfcl(_sample(), tc("f", {"a": 1}) + tc("f", {"a": 2}))])
    assert agg["overall"]["no_tool_accuracy"] == 0.5 and agg["overall"]["joint_accuracy"] == 1.0
    assert set(agg["per_category"]) == {"irrelevance", "parallel"}
