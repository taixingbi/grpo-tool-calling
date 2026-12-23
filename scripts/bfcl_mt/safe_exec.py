"""Safe replacement for BFCL's multi-turn executor (runs in .venv-bfcl).

Official path (bfcl_eval/eval_checker/multi_turn_eval/multi_turn_utils.py @6ea5797):
  * `eval(func_call)` on the model-produced string after a regex prepends an instance name, with a
    bypassable name denylist (kill, exit, ...). Arbitrary expressions would run.
  * Instances live in the module's `globals()` keyed by model name + entry id: state persists for
    the life of the process, so re-scoring in the same process reuses (mutated) instances.
This module keeps the official semantics where it matters for scoring and removes the unsafe parts:
  * a call string is parsed with `ast.parse(mode="eval")`; it must be a single call of a bare name,
    and every positional/keyword argument must be a Python literal (`ast.literal_eval`); anything
    else returns an execution-error string and executes nothing (documented difference: the official
    path would evaluate nested calls such as f(x=g(1)));
  * unknown names produce the same "Error during execution: name 'f' is not defined" string that
    eval would; denylisted names produce the official "not allowed" string;
  * instances are held in an explicit Registry that callers create per scoring run and clear per
    entry, so no state leaks between entries, models or runs;
  * result stringification is identical (str as-is; dict -> json.dumps, fallback str; else str).
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json

from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING, STATELESS_CLASSES

DENY = ["kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"]
ALLOWED_CLASSES = {"GorillaFileSystem", "MathAPI", "MessageAPI", "TwitterAPI", "TicketAPI", "TradingBot",
                   "TravelAPI", "VehicleControlAPI"}


class Registry:
    def __init__(self):
        self.instances: dict[str, object] = {}
        self.stats = {"calls": 0, "rejected_non_literal": 0, "unknown_name": 0, "denied": 0, "errors": 0}

    def clear(self):
        self.instances.clear()


def _instances(reg, initial_config, involved_classes, key, long_context):
    out, mapping = {}, {}
    for cls in involved_classes:
        if cls not in ALLOWED_CLASSES:
            raise ValueError(f"class {cls} not allowed in multi-turn execution")
        name = f"{key}::{cls}"
        if name not in reg.instances:
            inst = getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[cls]), cls)()
            if cls not in STATELESS_CLASSES:
                inst._load_scenario(copy.deepcopy(initial_config.get(cls, {})), long_context=long_context)
            reg.instances[name] = inst
        inst = reg.instances[name]
        out[cls] = inst
        for m, _ in inspect.getmembers(inst, predicate=inspect.ismethod):
            if not m.startswith("_"):
                mapping[m] = inst
    return out, mapping


def _parse(call: str):
    tree = ast.parse(call.strip(), mode="eval")
    node = tree.body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise SyntaxError("not a single call of a bare function name")
    args = [ast.literal_eval(a) for a in node.args]
    kwargs = {}
    for k in node.keywords:
        if k.arg is None:
            raise SyntaxError("**kwargs not allowed")
        kwargs[k.arg] = ast.literal_eval(k.value)
    return node.func.id, args, kwargs


def _stringify(r):
    if type(r) == str:  # noqa: E721  (mirror official type checks)
        return r
    if type(r) == dict:  # noqa: E721
        try:
            return json.dumps(r)
        except Exception:  # noqa: BLE001
            return str(r)
    return str(r)


def execute(reg: Registry, func_call_list, initial_config, involved_classes, key, long_context=False):
    insts, mapping = _instances(reg, initial_config, involved_classes, key, long_context)
    results = []
    for call in func_call_list:
        reg.stats["calls"] += 1
        head = call.split("(")[0] if "(" in call else call
        head = head.split(".")[1] if "." in head else head
        if head in DENY:
            reg.stats["denied"] += 1
            results.append(f"Error during execution: Function call {head} is not allowed.")
            continue
        try:
            name, args, kwargs = _parse(call)
        except (SyntaxError, ValueError, TypeError) as e:
            reg.stats["rejected_non_literal"] += 1
            results.append(f"Error during execution: unsupported call expression ({type(e).__name__})")
            continue
        if name not in mapping:
            reg.stats["unknown_name"] += 1
            results.append(f"Error during execution: name '{name}' is not defined")
            continue
        try:
            results.append(_stringify(getattr(mapping[name], name)(*args, **kwargs)))
        except Exception as e:  # noqa: BLE001  (official: any exception becomes a result string)
            reg.stats["errors"] += 1
            results.append(f"Error during execution: {str(e)}")
    return results, insts


def public_state(insts: dict) -> dict:
    """What the official state checker compares: non-underscore attributes."""
    return {c: {k: v for k, v in vars(i).items() if not k.startswith("_")} for c, i in insts.items()}
