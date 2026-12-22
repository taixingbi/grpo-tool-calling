"""Parse Qwen2.5 native (Hermes-style) tool calls from raw completions.

Qwen2.5 emits
    <tool_call>
    {"name": "f", "arguments": {...}}
    </tool_call>
once per call. Nothing is dropped silently: every <tool_call> block is accounted for as a
parsed call or a recorded error.

Two modes:
  * "lenient" (default): any whitespace around the JSON, an unclosed final block, a list of
    call objects in one block, and `arguments` serialized as a JSON string are accepted (each
    is flagged).
  * "bfcl": replicates the official BFCL QwenFCHandler extraction: regex
    `<tool_call>\\n(.*?)\\n</tool_call>`, blocks whose JSON fails are dropped.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_BFCL_BLOCK = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.S)
_OPEN = "<tool_call>"


@dataclass
class ParseResult:
    calls: list[dict] = field(default_factory=list)     # [{"name": str, "arguments": dict}]
    n_blocks: int = 0                                   # <tool_call> blocks seen (incl. broken)
    errors: list[str] = field(default_factory=list)     # one entry per unusable block
    flags: list[str] = field(default_factory=list)      # tolerated deviations
    text: str = ""                                      # completion with tool_call blocks removed
    decode_failed: bool = False                         # bfcl mode: decode_ast would raise

    @property
    def has_tool_call_attempt(self) -> bool:
        return self.n_blocks > 0

    @property
    def format_ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"calls": self.calls, "n_blocks": self.n_blocks, "errors": self.errors,
                "flags": self.flags, "text": self.text, "decode_failed": self.decode_failed}


def _coerce_call(obj: Any, res: ParseResult) -> list[dict] | None:
    if isinstance(obj, list):
        res.flags.append("list_in_block")
        out = []
        for o in obj:
            c = _coerce_call(o, res)
            if c is None:
                return None
            out += c
        return out
    if not isinstance(obj, dict):
        res.errors.append(f"block_not_object:{type(obj).__name__}")
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        res.errors.append("missing_name")
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if "arguments" not in obj:
        res.flags.append("no_arguments_key")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
            res.flags.append("arguments_as_string")
        except json.JSONDecodeError:
            res.errors.append("arguments_string_not_json")
            return None
    if not isinstance(args, dict):
        res.errors.append(f"arguments_not_object:{type(args).__name__}")
        return None
    return [{"name": name, "arguments": args}]


def _parse_json(body: str, res: ParseResult) -> list[dict] | None:
    body = body.strip()
    if not body:
        res.errors.append("empty_block")
        return None
    try:
        return _coerce_call(json.loads(body), res)
    except json.JSONDecodeError:
        pass
    # Several JSON objects in one block.
    dec, pos, objs = json.JSONDecoder(), 0, []
    try:
        while pos < len(body):
            obj, pos = dec.raw_decode(body, pos)
            objs.append(obj)
            while pos < len(body) and body[pos] in " \t\r\n,":
                pos += 1
    except json.JSONDecodeError:
        res.errors.append("invalid_json")
        return None
    if len(objs) > 1:
        res.flags.append("multiple_objects_in_block")
    return _coerce_call(objs, res) if len(objs) > 1 else _coerce_call(objs[0], res)


def parse_tool_calls(completion: str, mode: str = "lenient") -> ParseResult:
    res = ParseResult()
    if mode == "bfcl":
        # QwenFCHandler._extract_tool_calls keeps every block that json-decodes (bad JSON is
        # dropped); decode_ast then raises if any kept item is not {"name", "arguments": dict}.
        for body in _BFCL_BLOCK.findall(completion):
            res.n_blocks += 1
            try:
                obj = json.loads(body)
            except Exception:  # noqa: BLE001
                res.errors.append("invalid_json(dropped_by_bfcl)")
                continue
            if (isinstance(obj, dict) and isinstance(obj.get("name"), str)
                    and isinstance(obj.get("arguments"), dict)):
                res.calls.append({"name": obj["name"], "arguments": obj["arguments"]})
            else:
                res.decode_failed = True
                res.errors.append("not_a_call_object(decode_ast_raises)")
        if res.decode_failed:
            res.calls = []
        res.text = _BFCL_BLOCK.sub("", completion).strip()
        return res

    last = 0
    pieces = []
    for m in _BLOCK.finditer(completion):
        res.n_blocks += 1
        pieces.append(completion[last:m.start()])
        last = m.end()
        body = m.group(1)
        if not (body.startswith("\n") and body.endswith("\n")):
            res.flags.append("nonstandard_whitespace")
        calls = _parse_json(body, res)
        if calls is not None:
            res.calls += calls
    tail = completion[last:]
    if _OPEN in tail:  # unclosed final block (often truncation)
        res.n_blocks += 1
        idx = tail.index(_OPEN)
        pieces.append(tail[:idx])
        res.flags.append("unclosed_block")
        calls = _parse_json(tail[idx + len(_OPEN):], res)
        if calls is not None:
            res.calls += calls
    else:
        pieces.append(tail)
    res.text = "".join(pieces).strip()
    return res
