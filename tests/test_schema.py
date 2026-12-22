import copy

import pytest

from src.datasets.schema import make_sample, validate_sample

TOOL = {
    "name": "get_order_status", "description": "Retrieve order status",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                    "verbose": {"type": "boolean"}},
                   "required": ["order_id"]},
}


def sample(**over):
    base = make_sample(
        sample_id="example-001", source="unit", task_type="single_step",
        messages=[{"role": "user", "content": "Find the current status of order 123"}],
        tools=[TOOL], expected_tool_calls=[{"name": "get_order_status", "arguments": {"order_id": "123"}}],
    )
    base.update(over)
    return base


def test_spec_example_is_valid():
    assert validate_sample(sample()) == []


def test_missing_top_level_field():
    s = sample()
    del s["tools"]
    assert any("tools" in e for e in validate_sample(s))


def test_unknown_top_level_field_rejected():
    assert validate_sample(sample(extra=1))


def test_bad_task_type():
    assert validate_sample(sample(task_type="weird"))


@pytest.mark.parametrize("call,needle", [
    ({"name": "cancel_order", "arguments": {"order_id": "1"}}, "not in provided tools"),
    ({"name": "get_order_status", "arguments": {}}, "missing required argument 'order_id'"),
    ({"name": "get_order_status", "arguments": {"order_id": 123}}, "invalid"),
    ({"name": "get_order_status", "arguments": {"order_id": "1", "foo": 1}}, "unknown argument"),
])
def test_semantic_errors(call, needle):
    errs = validate_sample(sample(expected_tool_calls=[call]))
    assert any(needle in e for e in errs), errs


def test_no_tool_consistency():
    assert validate_sample(sample(task_type="no_tool", expected_tool_calls=[])) == []
    assert validate_sample(sample(task_type="no_tool"))           # has a call
    assert validate_sample(sample(expected_tool_calls=[]))        # single_step without a call


def test_parallel_needs_two_calls():
    c = {"name": "get_order_status", "arguments": {"order_id": "1"}}
    assert validate_sample(sample(task_type="parallel", expected_tool_calls=[c]))
    assert validate_sample(sample(task_type="parallel", expected_tool_calls=[c, c])) == []


def test_argument_options_and_alternatives():
    ok = sample(argument_options=[{"order_id": {"values": ["123", "#123"], "omittable": False}}],
                alternative_tool_calls=[[{"name": "get_order_status", "arguments": {"order_id": "#123"}}]])
    assert validate_sample(ok) == []
    bad = copy.deepcopy(ok)
    bad["argument_options"][0]["order_id"]["values"] = ["999"]
    assert any("canonical value not among options" in e for e in validate_sample(bad))
    bad_alt = sample(alternative_tool_calls=[[{"name": "nope", "arguments": {}}]])
    assert validate_sample(bad_alt)


def test_duplicate_tool_names():
    assert any("duplicate" in e for e in validate_sample(sample(tools=[TOOL, TOOL])))


def test_malformed_tool_schema_reported_not_raised():
    t = copy.deepcopy(TOOL)
    t["parameters"]["required"] = True
    assert any("malformed" in e for e in validate_sample(sample(tools=[t])))


def test_needs_user_message():
    assert validate_sample(sample(messages=[{"role": "system", "content": "hi"}]))
