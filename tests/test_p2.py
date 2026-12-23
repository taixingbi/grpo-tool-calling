"""Unit tests for Phase 2 data and evaluation code (no downloaded data needed)."""
import json

import pytest

from scripts.p2_build_data import (classify_text_target, expression_label_errors, COMPUTABLE,
                                   COMPUTE_REFUSAL, HARMFUL)
from scripts.p2_evaluate import mcnemar_exact, transitions, group_of
from src.datasets.adapters import (AdapterError, when2call_to_sample, when2call_tool,
                                   xlam_irrelevance_to_sample)
from src.datasets.schema import validate_sample


# ------------------------------------------------------------------ adapters
def test_when2call_tool_top_level_required_kept():
    raw = json.dumps({"name": "get_stations", "description": "EV stations.",
                      "parameters": {"type": "dict", "properties": {
                          "region": {"description": "r", "type": "str", "default": ""},
                          "latitude": {"description": "lat", "type": "int", "default": "40.7"},
                          "limit": {"description": "n", "type": "int, optional", "default": 5}}},
                      "required": ["region", "latitude"]})
    t = when2call_tool(raw)
    assert t["parameters"]["type"] == "object"
    assert t["parameters"]["properties"]["latitude"]["type"] == "integer"
    # the source's explicit list wins over the xLAM default rule (latitude has a default)
    assert t["parameters"]["required"] == ["region", "latitude"]


def test_when2call_sample_text_target():
    rec = {"tools": [], "messages": [{"role": "user", "content": "Weather in Oslo?"},
                                     {"role": "assistant", "content": "I'm unable to check live weather."}]}
    s = when2call_to_sample(rec, 3)
    assert s["sample_id"] == "when2call-00003" and s["task_type"] == "no_tool"
    assert s["messages"] == [{"role": "user", "content": "Weather in Oslo?"}]
    assert s["metadata"]["gold_text"].startswith("I'm unable")
    assert validate_sample(s) == []


def test_when2call_rejects_tool_call_targets():
    rec = {"tools": [], "messages": [{"role": "user", "content": "x"},
                                     {"role": "assistant", "content": "<tool_call>{}</tool_call>"}]}
    with pytest.raises(AdapterError):
        when2call_to_sample(rec, 0)


def test_xlam_irrelevance_adapter():
    rec = {"query": "Who won?", "answers": "[]",
           "tools": json.dumps([{"name": "f", "description": "d", "parameters": {
               "x": {"type": "str", "description": "x"}}}])}
    s = xlam_irrelevance_to_sample(rec, 7)
    assert s["expected_tool_calls"] == [] and s["metadata"]["gold_text"] is None
    assert s["tools"][0]["parameters"]["required"] == ["x"]
    with pytest.raises(AdapterError):
        xlam_irrelevance_to_sample({**rec, "answers": '[{"name": "f", "arguments": {}}]'}, 0)


# ------------------------------------------------------------------ label-error detector
def _sample(args, prop):
    return {"tools": [{"name": "t", "parameters": {"type": "object", "properties": {"p": prop}}}],
            "expected_tool_calls": [{"name": "t", "arguments": {"p": args}}]}


@pytest.mark.parametrize("value", ["math.pi / 2", "datetime.today().strftime('%Y')", "[0.02] * 10",
                                   "list(range(15))", "2025 - 2023", "[x for x in range(3)]"])
def test_expression_values_flagged(value):
    assert expression_label_errors(_sample(value, {"type": "string", "description": "a date"}))


@pytest.mark.parametrize("value", ["https://www.example.com/a//b", "1-5", "Paris", "2023-01-01", "x**2"])
def test_literals_not_flagged(value):
    prop = {"type": "string", "description": "a value"}
    if value == "x**2":   # code-taking parameter by description: exempt
        prop = {"type": "string", "description": "The function to integrate"}
    assert not expression_label_errors(_sample(value, prop))


def test_code_parameter_name_exempt():
    s = {"tools": [{"name": "t", "parameters": {"type": "object", "properties": {"function": {"type": "string"}}}}],
         "expected_tool_calls": [{"name": "t", "arguments": {"function": "lambda x: x ** 2"}}]}
    assert not expression_label_errors(s)


# ------------------------------------------------------------------ taxonomy
@pytest.mark.parametrize("query,text,expected", [
    ("Fetch comments from the YouTube video.",
     "To proceed, I'll need the specific video ID. Could you please provide the ID?", "clarification"),
    ("What is the current stock price of AAPL?",
     "Apologies, I'm unable to provide real-time stock prices.", "no_suitable_tool"),
    ("hi", "Hello! How can I help?", "no_tool_necessary"),
    ("What is the capital of France?", "The capital of France is Paris.", "direct_answer"),
])
def test_classify_text_target(query, text, expected):
    assert classify_text_target(query, text, 1) == expected


def test_computable_detection():
    assert COMPUTABLE.search("Find the next greater element for each number in the list [5, 7, 3]")
    assert COMPUTABLE.search("Reverse the sentence 'AI is evolving'")
    assert COMPUTE_REFUSAL.search("I'm unable to perform calculations or sort lists.")
    assert not COMPUTABLE.search("Get the weather in Tokyo tomorrow")


def test_harm_keyword_is_only_a_flag():
    # benign texts trip the keyword (manual review: 0/21 harmful) -> never a decision type by itself
    assert HARMFUL.search("Get a random skin for the AK-47 weapon in Counter-Strike")
    assert classify_text_target("Get a random skin for the AK-47 weapon",
                                "I'm sorry, I'm unable to fetch that.", 0) == "no_suitable_tool"


# ------------------------------------------------------------------ evaluation statistics
def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12
    assert abs(mcnemar_exact(28, 10) - mcnemar_exact(10, 28)) < 1e-15


def _r(sid, valid, cat=None, need=True, calls=1):
    return {"sample_id": sid, "official_valid": valid, "error_category": cat, "needs_call": need, "n_calls": calls}


def test_transitions_counts():
    ref = [_r("a", False, "unnecessary_tool_call", need=False, calls=1), _r("b", True),
           _r("c", False, "incorrect_argument_value"), _r("d", True)]
    new = [_r("a", True, need=False, calls=0), _r("b", False, "missing_tool_call", calls=0),
           _r("c", False, "incorrect_argument_value"), _r("d", True)]
    t = transitions(ref, new)
    assert t["decision"] == {"no_tool decision W->R": 1, "tool_required decision R->W": 1,
                             "tool_required decision R->R": 2}
    ex = t["execution_given_both_invoked"]          # c and d: both models invoked
    assert ex["n_both_invoked_tool_required"] == 2 and ex["fixed"] == 0 and ex["broken"] == 0
    assert t["overall"] == {"I->C": 1, "C->I": 1, "I->I": 1, "C->C": 1}
    assert t["by_group"]["unnecessary_tool_call"]["fixed (I->C)"] == 1
    assert t["by_group"]["missing_tool_call"]["introduced (C->I)"] == 1
    assert t["by_group"]["wrong_argument_value"]["persisted same type (I->I)"] == 1


def test_group_of_unknown_is_other():
    assert group_of(_r("x", False, None)) == "other"
    assert group_of(_r("x", True)) is None
