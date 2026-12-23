"""Arithmetic for the `calculate` tool without eval/exec.

The expression is parsed with `ast.parse(mode="eval")` and walked node by node; only numeric
literals, + - * / // % **, unary +/-, parentheses and a short allowlist of pure functions are
accepted. Names, attributes, subscripts, calls to anything else, comprehensions and lambdas are
rejected before any evaluation happens. Exponents and intermediate magnitudes are bounded so a
model cannot make the environment hang (e.g. 9**9**9).
"""
from __future__ import annotations

import ast
import math
import operator
import re

MAX_LEN = 200
MAX_ABS = 1e15
MAX_EXP = 64

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt,
          "floor": math.floor, "ceil": math.ceil}


class MathError(ValueError):
    pass


def _check(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise MathError("non-numeric value")
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        raise MathError("result is not finite")
    if abs(v) > MAX_ABS:
        raise MathError("magnitude limit exceeded")
    return v


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return _check(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > MAX_EXP:
            raise MathError("exponent limit exceeded")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise MathError("division by zero")
        return _check(_BIN[type(node.op)](a, b))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _check(_UN[type(node.op)](_eval(node.operand)))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and 1 <= len(node.args) <= 8):
        args = [_eval(a) for a in node.args]
        if node.func.id == "round" and len(args) == 2:
            args[1] = int(args[1])
        try:
            return _check(_FUNCS[node.func.id](*args))
        except (TypeError, ValueError) as e:
            raise MathError(str(e)) from None
    raise MathError(f"unsupported syntax: {type(node).__name__}")


def safe_eval(expr: str) -> float | int:
    if not isinstance(expr, str) or not expr.strip():
        raise MathError("empty expression")
    if len(expr) > MAX_LEN:
        raise MathError(f"expression longer than {MAX_LEN} characters")
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    if not re.search(r"[A-Za-z]", expr):  # thousands separators only when no function call
        expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise MathError("could not parse expression") from None
    v = _eval(tree)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e12:
        return int(v)
    return round(v, 10) if isinstance(v, float) else v
