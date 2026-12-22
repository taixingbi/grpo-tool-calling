"""Canonical tool-calling sample schema and validation.

A canonical sample (one decision point for the model):

{
  "sample_id": "xlam60k-000001",
  "source": "xlam60k",                      # dataset key in data/manifests/
  "task_type": "single_step",               # see TASK_TYPES
  "messages": [{"role": "user", "content": "..."}],   # context up to the decision
  "tools": [{"name", "description", "parameters": <JSON Schema object>}],
  "expected_tool_calls": [{"name": str, "arguments": {...}}],   # canonical reference; [] => no tool
  "argument_options": [ {param: {"values": [...], "omittable": bool}} ] | null,
        # optional, parallel to expected_tool_calls: every acceptable value per argument
        # (BFCL-style). When absent, `arguments` is the only accepted value.
  "alternative_tool_calls": [[call, ...], ...] | null,   # other complete valid answers
  "order_sensitive": bool,                  # False => calls may be emitted in any order
  "metadata": {...}                         # free-form provenance (original id, revision, ...)
}

Validation has two levels:
  * structural  - the record matches CANONICAL_JSON_SCHEMA;
  * semantic    - every expected call names a provided tool, has all required arguments,
                  no unknown arguments (unless additionalProperties allows), and the argument
                  values validate against that tool's parameter schema.
"""
from __future__ import annotations

import copy
from typing import Any

import jsonschema
from jsonschema import Draft202012Validator

TASK_TYPES = ("single_step", "parallel", "multi_step", "no_tool", "multi_turn")
ROLES = ("system", "user", "assistant", "tool")

_TOOL_CALL = {
    "type": "object",
    "required": ["name", "arguments"],
    "properties": {"name": {"type": "string", "minLength": 1}, "arguments": {"type": "object"}},
    "additionalProperties": False,
}

CANONICAL_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["sample_id", "source", "task_type", "messages", "tools", "expected_tool_calls"],
    "properties": {
        "sample_id": {"type": "string", "minLength": 1},
        "source": {"type": "string", "minLength": 1},
        "task_type": {"enum": list(TASK_TYPES)},
        "messages": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object", "required": ["role"],
                "properties": {
                    "role": {"enum": list(ROLES)},
                    "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array", "items": _TOOL_CALL},
                    "name": {"type": "string"},
                },
            },
        },
        "tools": {
            "type": "array",
            "items": {
                "type": "object", "required": ["name", "parameters"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "description": {"type": "string"},
                    "parameters": {"type": "object"},
                },
            },
        },
        "expected_tool_calls": {"type": "array", "items": _TOOL_CALL},
        "argument_options": {
            "type": ["array", "null"],
            "items": {
                "type": "object",
                "additionalProperties": {
                    "type": "object", "required": ["values", "omittable"],
                    "properties": {"values": {"type": "array"}, "omittable": {"type": "boolean"}},
                },
            },
        },
        "alternative_tool_calls": {"type": ["array", "null"], "items": {"type": "array", "items": _TOOL_CALL}},
        "order_sensitive": {"type": "boolean"},
        "metadata": {"type": "object"},
    },
    "additionalProperties": False,
}

_STRUCTURAL = Draft202012Validator(CANONICAL_JSON_SCHEMA)


def structural_errors(sample: dict) -> list[str]:
    return [f"structure: {'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            for e in _STRUCTURAL.iter_errors(sample)]


def _check_call(call: dict, tools: dict[str, dict], where: str) -> list[str]:
    errs = []
    tool = tools.get(call["name"])
    if tool is None:
        return [f"{where}: tool '{call['name']}' not in provided tools"]
    params = tool.get("parameters") or {"type": "object", "properties": {}}
    props = params.get("properties", {}) or {}
    required = params.get("required", []) or []
    if not isinstance(props, dict) or not isinstance(required, list):
        return [f"{where}: tool '{call['name']}' has malformed parameter schema"]
    for r in required:
        if r not in call["arguments"]:
            errs.append(f"{where}: missing required argument '{r}'")
    # Tool-calling convention: an argument not declared in `properties` is a hallucinated
    # argument unless the schema explicitly allows extras (additionalProperties truthy).
    if not params.get("additionalProperties"):
        unknown = [a for a in call["arguments"] if a not in props]
        if unknown:
            errs.append(f"{where}: unknown argument(s) {unknown}")
    # Value/type check per declared property only (missing/unknown handled above).
    for arg, val in call["arguments"].items():
        if arg in props:
            try:
                jsonschema.validate(val, props[arg])
            except jsonschema.ValidationError as e:
                errs.append(f"{where}: argument '{arg}' invalid: {e.message[:160]}")
            except jsonschema.SchemaError as e:
                errs.append(f"{where}: tool '{call['name']}' has invalid schema for '{arg}': {e.message[:120]}")
    return errs


def semantic_errors(sample: dict) -> list[str]:
    errs: list[str] = []
    names = [t["name"] for t in sample["tools"]]
    if len(names) != len(set(names)):
        errs.append("tools: duplicate tool names")
    tools = {t["name"]: t for t in sample["tools"]}
    calls = sample["expected_tool_calls"]
    tt = sample["task_type"]
    if tt == "no_tool" and calls:
        errs.append("task_type no_tool but expected_tool_calls is non-empty")
    if tt != "no_tool" and not calls:
        errs.append(f"task_type {tt} but expected_tool_calls is empty")
    if tt == "single_step" and len(calls) != 1:
        errs.append(f"task_type single_step but {len(calls)} expected calls")
    if tt in ("parallel", "multi_step") and len(calls) < 2:
        errs.append(f"task_type {tt} but {len(calls)} expected calls")
    for i, c in enumerate(calls):
        errs += _check_call(c, tools, f"expected_tool_calls[{i}]")
    opts = sample.get("argument_options")
    if opts is not None:
        if len(opts) != len(calls):
            errs.append("argument_options length differs from expected_tool_calls")
        else:
            for i, (o, c) in enumerate(zip(opts, calls)):
                for arg, spec in o.items():
                    if not spec["values"] and not spec["omittable"]:
                        errs.append(f"argument_options[{i}].{arg}: no acceptable value")
                    if arg in c["arguments"] and c["arguments"][arg] not in spec["values"]:
                        errs.append(f"argument_options[{i}].{arg}: canonical value not among options")
    for j, alt in enumerate(sample.get("alternative_tool_calls") or []):
        for i, c in enumerate(alt):
            errs += _check_call(c, tools, f"alternative_tool_calls[{j}][{i}]")
    if not any(m["role"] == "user" for m in sample["messages"]):
        errs.append("messages: no user message")
    return errs


def validate_sample(sample: dict) -> list[str]:
    """Return all problems with a sample ([] means valid)."""
    s = structural_errors(sample)
    return s if s else semantic_errors(sample)


def make_sample(**kw) -> dict:
    """Build a sample with defaults filled in; does not validate."""
    base = {"argument_options": None, "alternative_tool_calls": None,
            "order_sensitive": False, "metadata": {}}
    base.update(copy.deepcopy(kw))
    return base
