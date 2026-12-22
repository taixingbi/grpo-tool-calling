"""Convert source-specific tool parameter formats to JSON Schema (draft 2020-12).

* BFCL uses JSON-Schema-like dicts with non-standard type names (dict, float, tuple, any).
* xLAM uses a flat {param: {"type": "<python type string>", "description", "default"}} map
  where optional parameters are marked "..., optional".
"""
from __future__ import annotations

import re
from typing import Any

_BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "int": "integer",
               "str": "string", "bool": "boolean", "list": "array"}
_JSON_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def normalize_json_schema(node: Any) -> Any:
    """Recursively map BFCL/Glaive-style type names to JSON Schema types."""
    if isinstance(node, list):
        return [normalize_json_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            t = _BFCL_TYPES.get(v, v)
            if t == "any":
                continue  # unconstrained
            if t in _JSON_TYPES:
                out["type"] = t
            # unknown type names are dropped (unconstrained) rather than producing an invalid schema
        elif k == "properties" and isinstance(v, dict):
            out[k] = {p: normalize_json_schema(s) for p, s in v.items()}
        elif k in ("items", "additionalProperties", "anyOf", "oneOf", "allOf"):
            out[k] = normalize_json_schema(v)
        else:
            out[k] = v
    return out


_PY_SCALARS = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
               "float": "number", "number": "number", "bool": "boolean", "boolean": "boolean"}


def _has_top_level_comma(s: str) -> bool:
    depth = 0
    for ch in s:
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            return True
    return False


def python_type_to_schema(type_str: str) -> tuple[dict, bool]:
    """Map an xLAM python-ish type string to (json_schema, optional)."""
    s = (type_str or "").strip()
    # xLAM variants: "str, optional", "str, optional, default='x'", "int, optional, default=100",
    # "str, default='elonmusk'" (a default without "optional" is still treated as required).
    s = re.sub(r",\s*default\b.*$", "", s, flags=re.I).strip()
    optional = bool(re.search(r",\s*optional\s*$", s, re.I)) or s.lower().startswith("optional[")
    s = re.sub(r",\s*optional\s*$", "", s, flags=re.I).strip()
    m = re.fullmatch(r"(?i)optional\[(.*)\]", s)
    if m:
        s = m.group(1).strip()
    low = s.lower()
    if low in _PY_SCALARS:
        return {"type": _PY_SCALARS[low]}, optional
    head = re.split(r"[\[\s]", low, maxsplit=1)[0]
    if head in ("list", "tuple", "set", "sequence"):
        inner = re.fullmatch(r"(?i)\w+\[(.*)\]", s)
        if inner and not _has_top_level_comma(inner.group(1)) and head != "tuple":
            item, _ = python_type_to_schema(inner.group(1))
            return {"type": "array", **({"items": item} if item else {})}, optional
        return {"type": "array"}, optional
    if head in ("dict", "mapping", "object"):
        return {"type": "object"}, optional
    if low == "none":
        return {"type": "null"}, optional
    return {}, optional  # Any, Callable, Union[...], unknown: unconstrained


def xlam_parameters_to_schema(params: dict) -> dict:
    props, required = {}, []
    for name, spec in (params or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        schema, optional = python_type_to_schema(str(spec.get("type", "")))
        if spec.get("description"):
            schema["description"] = spec["description"]
        has_default = "default" in spec and spec["default"] not in (None, "")
        if has_default:
            schema["default"] = spec["default"]
        props[name] = schema
        # xLAM convention (measured in P1): params with a default behave as optional; 2,991 of
        # 3,757 omitted "required" args have one. Required = not optional and no default.
        if not optional and not has_default:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}
