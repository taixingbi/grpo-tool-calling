"""Source dataset -> canonical sample adapters.

Each adapter yields canonical samples (see schema.py). Parse problems are not swallowed:
an adapter raises AdapterError for records it cannot convert, and callers count them.
"""
from __future__ import annotations

import json
import re
from typing import Iterator

from .normalize import normalize_json_schema, xlam_parameters_to_schema
from .schema import make_sample


class AdapterError(ValueError):
    pass


# ---------------------------------------------------------------- xLAM function-calling 60k
def xlam_to_sample(rec: dict, source: str = "xlam60k") -> dict:
    """xLAM record: {"id", "query", "tools": json-str, "answers": json-str}."""
    try:
        tools_raw = json.loads(rec["tools"]) if isinstance(rec["tools"], str) else rec["tools"]
        answers = json.loads(rec["answers"]) if isinstance(rec["answers"], str) else rec["answers"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise AdapterError(f"xlam {rec.get('id')}: unparsable tools/answers: {e}") from e
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": xlam_parameters_to_schema(t.get("parameters") or {})} for t in tools_raw]
    calls = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in answers]
    n = len(calls)
    return make_sample(
        sample_id=f"{source}-{int(rec['id']):06d}" if str(rec.get("id", "")).isdigit() else f"{source}-{rec['id']}",
        source=source,
        task_type="no_tool" if n == 0 else ("single_step" if n == 1 else "parallel"),
        messages=[{"role": "user", "content": rec["query"]}],
        tools=tools, expected_tool_calls=calls, order_sensitive=False,
        metadata={"original_id": rec.get("id"), "raw_tools": tools_raw},
    )


# ---------------------------------------------------------------- Glaive function-calling v2
_GLAIVE_SEG = re.compile(r"(?:^|\n)\s*(USER|ASSISTANT|FUNCTION RESPONSE):\s?")
_GLAIVE_NAME = re.compile(r"<functioncall>\s*\{\s*\"name\"\s*:\s*\"([^\"]+)\"\s*,\s*\"arguments\"\s*:")
_EOT = "<|endoftext|>"


def parse_glaive_tools(system: str) -> list[dict]:
    """Extract the concatenated JSON function objects from a Glaive system prompt."""
    idx = system.find("{")
    if idx < 0:
        return []
    dec, tools, s = json.JSONDecoder(), [], system[idx:]
    pos = 0
    while True:
        while pos < len(s) and s[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(s) or s[pos] != "{":
            break
        try:
            obj, pos = dec.raw_decode(s, pos)
        except json.JSONDecodeError as e:
            raise AdapterError(f"glaive: bad function JSON in system prompt: {e}") from e
        tools.append(obj)
    return tools


def parse_glaive_call(text: str) -> dict | None:
    """Return {"name", "arguments"} for a functioncall turn, None for a text turn."""
    if "<functioncall>" not in text:
        return None
    m = _GLAIVE_NAME.search(text)
    if not m:
        raise AdapterError(f"glaive: unparsable functioncall: {text[:120]!r}")
    rest = text[m.end():].lstrip()
    if rest.startswith("'"):
        # arguments serialized as a single-quoted JSON string; inner quotes escaped as \'
        end = rest.rfind("'")
        if end <= 0:
            raise AdapterError(f"glaive: unterminated arguments string: {rest[:120]!r}")
        raw = rest[1:end].replace("\\'", "'")
    elif rest.startswith("{"):
        try:
            args, _ = json.JSONDecoder().raw_decode(rest)
        except json.JSONDecodeError as e:
            raise AdapterError(f"glaive: arguments not JSON: {rest[:120]!r}") from e
        raw = None
    else:
        raise AdapterError(f"glaive: unparsable functioncall: {text[:120]!r}")
    if raw is not None:
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            raise AdapterError(f"glaive: arguments not JSON: {raw[:120]!r}") from e
    if not isinstance(args, dict):
        raise AdapterError("glaive: arguments not an object")
    return {"name": m.group(1), "arguments": args}


def glaive_to_samples(rec: dict, index: int, decision_points: str = "first",
                      source: str = "glaive_v2") -> Iterator[dict]:
    """One sample per assistant decision point ("first" or "all")."""
    raw_tools = parse_glaive_tools(rec["system"])
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": normalize_json_schema(t.get("parameters") or {"type": "object", "properties": {}})}
             for t in raw_tools]
    parts = _GLAIVE_SEG.split(rec["chat"])
    # parts = [prefix, ROLE, text, ROLE, text, ...]
    segs = [(parts[i], parts[i + 1].replace(_EOT, "").strip()) for i in range(1, len(parts) - 1, 2)]
    if not segs:
        raise AdapterError(f"glaive {index}: no chat segments")
    messages: list[dict] = []
    k = 0
    for role, text in segs:
        if role == "USER":
            messages.append({"role": "user", "content": text})
        elif role == "FUNCTION RESPONSE":
            messages.append({"role": "tool", "content": text})
        else:
            call = parse_glaive_call(text)
            if messages and any(m["role"] == "user" for m in messages):
                n_user = sum(m["role"] == "user" for m in messages)
                after_tool = messages[-1]["role"] == "tool"
                no_tool_reason = None
                if call is None:
                    no_tool_reason = ("post_tool_response" if after_tool else
                                      "no_tools_available" if not tools else "tools_not_needed")
                yield make_sample(
                    sample_id=f"{source}-{index:06d}-{k}", source=source,
                    task_type=("no_tool" if call is None else
                               ("multi_turn" if n_user > 1 or any(m["role"] == "tool" for m in messages)
                                else "single_step")),
                    messages=list(messages), tools=tools,
                    expected_tool_calls=[] if call is None else [call],
                    metadata={"original_index": index, "decision_point": k,
                              "no_tool_reason": no_tool_reason,
                              "gold_text": text if call is None else None},
                )
                k += 1
                if decision_points == "first":
                    return
            messages.append({"role": "assistant", "content": None if call else text,
                             **({"tool_calls": [call]} if call else {})})


# ---------------------------------------------------------------- BFCL v4 (single-turn AST)
BFCL_TASK_TYPE = {
    "simple_python": "single_step", "multiple": "single_step",
    "live_simple": "single_step", "live_multiple": "single_step",
    "parallel": "parallel", "parallel_multiple": "parallel",
    "live_parallel": "parallel", "live_parallel_multiple": "parallel",
    "irrelevance": "no_tool", "live_irrelevance": "no_tool",
}


_BFCL_OMIT = ("", None)  # BFCL: "" (and None for null defaults) mean "may be omitted"


def _bfcl_resolve(value):
    """Canonical value from a BFCL option: dict values hold nested option lists."""
    if isinstance(value, dict):
        out = {}
        for k, opts in value.items():
            if isinstance(opts, list):
                concrete = [v for v in opts if v not in _BFCL_OMIT]
                if concrete:
                    out[k] = _bfcl_resolve(concrete[0])
            else:
                out[k] = opts
        return out
    return value


def bfcl_to_sample(rec: dict, answer: dict | None, category: str, source: str = "bfcl_v4") -> dict:
    if category not in BFCL_TASK_TYPE:
        raise AdapterError(f"bfcl: unsupported category {category}")
    if len(rec["question"]) != 1:
        raise AdapterError(f"bfcl {rec['id']}: multi-turn question in single-turn category")
    tools = [{"name": f["name"], "description": f.get("description", ""),
              "parameters": normalize_json_schema(f.get("parameters") or {"type": "object", "properties": {}})}
             for f in rec["function"]]
    calls, options = [], []
    for gt in (answer or {}).get("ground_truth", []):
        (name, params), = gt.items()
        args, opt = {}, {}
        for p, values in params.items():
            omittable = any(v in _BFCL_OMIT for v in values)
            concrete = [_bfcl_resolve(v) for v in values if v not in _BFCL_OMIT]
            opt[p] = {"values": concrete, "omittable": omittable}
            if concrete:
                args[p] = concrete[0]
        calls.append({"name": name, "arguments": args})
        options.append(opt)
    task_type = BFCL_TASK_TYPE[category]
    if task_type == "parallel" and len(calls) == 1:
        task_type = "single_step"
    return make_sample(
        sample_id=f"{source}-{rec['id']}", source=source, task_type=task_type,
        messages=[{"role": m["role"], "content": m["content"]} for m in rec["question"][0]],
        tools=tools, expected_tool_calls=calls,
        argument_options=options if answer else None, order_sensitive=False,
        # Raw BFCL function docs and ground truth are kept verbatim: BFCL-compatible scoring needs
        # nested option lists (dict params) and BFCL type names (any/tuple/float) that the
        # normalized canonical fields do not preserve. Never used as training targets.
        metadata={"original_id": rec["id"], "category": category,
                  "bfcl_function": rec["function"],
                  "bfcl_ground_truth": (answer or {}).get("ground_truth")},
    )


# ---------------------------------------------------------------- xlam-irrelevance-7.5k (Hammer)
def xlam_irrelevance_to_sample(rec: dict, index: int, source: str = "xlam_irrelevance") -> dict:
    """{"query", "tools": json-str (xLAM format, gold tool removed), "answers": "[]"}.
    The source has NO assistant text: a response target must be supplied by the caller."""
    try:
        tools_raw = json.loads(rec["tools"]) if isinstance(rec["tools"], str) else rec["tools"]
        answers = json.loads(rec["answers"]) if isinstance(rec["answers"], str) else rec["answers"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise AdapterError(f"xlam_irrelevance {index}: unparsable tools/answers: {e}") from e
    if answers:
        raise AdapterError(f"xlam_irrelevance {index}: non-empty answers")
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": xlam_parameters_to_schema(t.get("parameters") or {})} for t in tools_raw]
    return make_sample(
        sample_id=f"{source}-{index:05d}", source=source, task_type="no_tool",
        messages=[{"role": "user", "content": rec["query"]}], tools=tools, expected_tool_calls=[],
        metadata={"original_index": index, "raw_tools": tools_raw, "gold_text": None,
                  "no_tool_reason": "no_tools_available" if not tools else "tools_not_relevant"},
    )


# ---------------------------------------------------------------- When2Call (NVIDIA) train_sft
def when2call_tool(raw: str | dict) -> dict:
    """When2Call tools: {"name", "description", "parameters": {"type": "dict", "properties":
    {p: {"type": "<xLAM python type>", ...}}}, "required": [...]} with `required` at the TOP
    level (31,617 of 34,287 tools) or absent. Types use xLAM strings, so properties go through
    the xLAM converter; the source's explicit `required` list is kept as the label."""
    t = json.loads(raw) if isinstance(raw, str) else raw
    params = t.get("parameters") or {}
    props = params.get("properties", params if "type" not in params else {}) or {}
    schema = xlam_parameters_to_schema(props)
    req = t.get("required", params.get("required"))
    if isinstance(req, list):
        schema["required"] = [r for r in req if r in schema["properties"]]
    return {"name": t["name"], "description": t.get("description", ""), "parameters": schema}


def when2call_to_sample(rec: dict, index: int, source: str = "when2call") -> dict:
    msgs = rec.get("messages") or []
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[0]["role"] != "user":
        raise AdapterError(f"when2call {index}: unexpected message structure")
    text = msgs[-1]["content"]
    if not isinstance(text, str) or not text.strip() or "<tool_call>" in text or "TOOLCALL" in text:
        raise AdapterError(f"when2call {index}: target is not a text reply")
    try:
        tools = [when2call_tool(t) for t in rec.get("tools") or []]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise AdapterError(f"when2call {index}: unparsable tool: {e}") from e
    return make_sample(
        sample_id=f"{source}-{index:05d}", source=source, task_type="no_tool",
        messages=[{"role": m["role"], "content": m["content"]} for m in msgs[:-1]],
        tools=tools, expected_tool_calls=[],
        metadata={"original_index": index, "gold_text": text,
                  "no_tool_reason": "no_tools_available" if not tools else "text_reply"},
    )
