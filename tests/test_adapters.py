"""Adapter tests on hand-written fixtures in each source's documented format."""
import json

import pytest

from src.datasets.adapters import (AdapterError, bfcl_to_sample, glaive_to_samples,
                                   parse_glaive_call, xlam_to_sample)
from src.datasets.normalize import normalize_json_schema, python_type_to_schema
from src.datasets.schema import validate_sample

# --- normalize ---------------------------------------------------------------------------


@pytest.mark.parametrize("s,schema,opt", [
    ("str", {"type": "string"}, False),
    ("int, optional", {"type": "integer"}, True),
    ("float", {"type": "number"}, False),
    ("List[int]", {"type": "array", "items": {"type": "integer"}}, False),
    ("List[Dict[str, Any]], optional", {"type": "array", "items": {"type": "object"}}, True),
    ("Tuple[int, int]", {"type": "array"}, False),
    ("Optional[str]", {"type": "string"}, True),
    ("Callable", {}, False),
    ("str, optional, default='fr-FR'", {"type": "string"}, True),
    ("int, optional, default=100", {"type": "integer"}, True),
    ("str, default='elonmusk'", {"type": "string"}, False),
    ("set", {"type": "array"}, False),
    ("List[Union[int, float]]", {"type": "array"}, False),
])
def test_python_type_to_schema(s, schema, opt):
    assert python_type_to_schema(s) == (schema, opt)


def test_normalize_bfcl_types_recursive():
    out = normalize_json_schema({"type": "dict", "properties": {
        "a": {"type": "float"}, "b": {"type": "tuple", "items": {"type": "integer"}},
        "c": {"type": "any"}, "d": {"type": "dict", "properties": {"e": {"type": "float"}}}}})
    assert out["type"] == "object"
    assert out["properties"]["a"] == {"type": "number"}
    assert out["properties"]["b"] == {"type": "array", "items": {"type": "integer"}}
    assert out["properties"]["c"] == {}
    assert out["properties"]["d"]["properties"]["e"] == {"type": "number"}


# --- xLAM --------------------------------------------------------------------------------
XLAM = {
    "id": 7,
    "query": "Where can I find live giveaways for beta access and games?",
    "tools": json.dumps([{"name": "live_giveaways_by_type",
                          "description": "Retrieve live giveaways from the GamerPower API based on the specified type.",
                          "parameters": {"type": {"description": "The type of giveaways to retrieve (e.g., game, loot, beta).",
                                                  "type": "str", "default": "game"}}}]),
    "answers": json.dumps([{"name": "live_giveaways_by_type", "arguments": {"type": "beta"}},
                           {"name": "live_giveaways_by_type", "arguments": {"type": "game"}}]),
}


def test_xlam_parallel():
    s = xlam_to_sample(XLAM)
    assert s["sample_id"] == "xlam60k-000007"
    assert s["task_type"] == "parallel" and len(s["expected_tool_calls"]) == 2
    assert s["tools"][0]["parameters"]["required"] == []      # has default "game" -> optional (D-011)
    assert s["tools"][0]["parameters"]["properties"]["type"]["default"] == "game"
    assert validate_sample(s) == []


def test_xlam_required_rule():
    from src.datasets.normalize import xlam_parameters_to_schema
    sch = xlam_parameters_to_schema({"a": {"type": "int"}, "b": {"type": "int", "default": 3},
                                     "c": {"type": "str, optional"}, "d": {"type": "str", "default": ""}})
    assert sch["required"] == ["a", "d"]


def test_xlam_single_and_bad_json():
    rec = dict(XLAM, answers=json.dumps([{"name": "live_giveaways_by_type", "arguments": {"type": "loot"}}]))
    assert xlam_to_sample(rec)["task_type"] == "single_step"
    with pytest.raises(AdapterError):
        xlam_to_sample(dict(XLAM, tools="[{not json"))


# --- Glaive ------------------------------------------------------------------------------
GLAIVE_SYS = ('SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n'
              '{\n "name": "get_news", "description": "Get news",\n "parameters": {"type": "object",'
              ' "properties": {"country": {"type": "string"}}, "required": ["country"]}\n}\n')
GLAIVE_CHAT = ("USER: News for the US?\n\n\nASSISTANT: <functioncall> {\"name\": \"get_news\", \"arguments\": "
               "'{\"country\": \"United States\"}'} <|endoftext|>\n\n\nFUNCTION RESPONSE: {\"headlines\": [\"a\"]}\n\n\n"
               "ASSISTANT: Here are the headlines: a <|endoftext|>\n\n\nUSER: Thanks!\n\n\n"
               "ASSISTANT: You're welcome! <|endoftext|>\n")


def test_glaive_first_decision():
    (s,) = list(glaive_to_samples({"system": GLAIVE_SYS, "chat": GLAIVE_CHAT}, 3))
    assert s["task_type"] == "single_step"
    assert s["expected_tool_calls"] == [{"name": "get_news", "arguments": {"country": "United States"}}]
    assert validate_sample(s) == []


def test_glaive_all_decisions():
    ss = list(glaive_to_samples({"system": GLAIVE_SYS, "chat": GLAIVE_CHAT}, 3, "all"))
    assert [s["task_type"] for s in ss] == ["single_step", "no_tool", "no_tool"]
    assert [s["metadata"]["no_tool_reason"] for s in ss] == [None, "post_tool_response", "tools_not_needed"]
    assert ss[1]["messages"][-1]["role"] == "tool"
    assert ss[1]["messages"][1]["tool_calls"][0]["name"] == "get_news"
    assert all(validate_sample(s) == [] for s in ss)


def test_glaive_no_functions():
    rec = {"system": "SYSTEM: You are a helpful assistant, with no access to external functions.\n",
           "chat": "USER: Hi\n\n\nASSISTANT: Hello! <|endoftext|>\n"}
    (s,) = list(glaive_to_samples(rec, 0))
    assert s["tools"] == [] and s["task_type"] == "no_tool"
    assert s["metadata"]["no_tool_reason"] == "no_tools_available"


@pytest.mark.parametrize("text,args", [
    ('<functioncall> {"name": "f", "arguments": \'{"a": 1}\'}', {"a": 1}),
    ('<functioncall> {"name": "f", "arguments": {"a": 1}}', {"a": 1}),
    ('<functioncall> {"name": "f", "arguments": \'{"t": "it\\\'s"}\'}', {"t": "it's"}),
    ('<functioncall> {"name": "f", "arguments": \'{}\'}', {}),
])
def test_parse_glaive_call_variants(text, args):
    assert parse_glaive_call(text) == {"name": "f", "arguments": args}


def test_parse_glaive_call_text_and_garbage():
    assert parse_glaive_call("plain answer") is None
    with pytest.raises(AdapterError):
        parse_glaive_call("<functioncall> oops")


# --- BFCL --------------------------------------------------------------------------------
BFCL_Q = {"id": "simple_python_0",
          "question": [[{"role": "user", "content": "Area of a triangle with base 10 and height 5."}]],
          "function": [{"name": "calculate_triangle_area", "description": "Area.",
                        "parameters": {"type": "dict", "properties": {
                            "base": {"type": "integer"}, "height": {"type": "integer"},
                            "unit": {"type": "string"}}, "required": ["base", "height"]}}]}
BFCL_A = {"id": "simple_python_0",
          "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]}


def test_bfcl_simple_with_options():
    s = bfcl_to_sample(BFCL_Q, BFCL_A, "simple_python")
    assert s["task_type"] == "single_step"
    assert s["expected_tool_calls"] == [{"name": "calculate_triangle_area",
                                         "arguments": {"base": 10, "height": 5, "unit": "units"}}]
    assert s["argument_options"][0]["unit"] == {"values": ["units"], "omittable": True}
    assert s["tools"][0]["parameters"]["type"] == "object"
    assert validate_sample(s) == []


def test_bfcl_nested_dict_options_resolved():
    q = {"id": "x", "question": [[{"role": "user", "content": "u"}]],
         "function": [{"name": "f", "parameters": {"type": "dict", "properties": {
             "info": {"type": "dict", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}},
             "required": ["info"]}}]}
    a = {"id": "x", "ground_truth": [{"f": {"info": [{"name": ["Ann", "ann"], "age": ["", None]}]}}]}
    s = bfcl_to_sample(q, a, "simple_python")
    assert s["expected_tool_calls"][0]["arguments"] == {"info": {"name": "Ann"}}
    assert validate_sample(s) == []


def test_bfcl_irrelevance_and_parallel():
    s = bfcl_to_sample(BFCL_Q, None, "irrelevance")
    assert s["task_type"] == "no_tool" and s["expected_tool_calls"] == []
    assert validate_sample(s) == []
    a2 = {"id": "p", "ground_truth": BFCL_A["ground_truth"] * 2}
    assert bfcl_to_sample(BFCL_Q, a2, "parallel")["task_type"] == "parallel"
    with pytest.raises(AdapterError):
        bfcl_to_sample(BFCL_Q, BFCL_A, "multi_turn_base")
