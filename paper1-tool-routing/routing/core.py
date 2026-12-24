"""Routing representation, router interface, output parsing and metrics.

A routing example:
  {"id", "request", "candidates": [{"tool_id", "name", "description"}], "gold": ["<tool_id>", ...] | ["NO_CALL"],
   "label": "tool" | "no_call", "gold_name", "provenance": {...}, "split", "track", "k"}
The router sees ONLY the request and the candidates (ids, names, descriptions). It returns exactly "NO_CALL" or one
candidate tool_id. It never executes tools, fills arguments or writes answers (those are downstream components).
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

NO_CALL = "NO_CALL"
OUTCOMES = ["correct_no_call", "correct_tool", "unnecessary_call", "missed_call", "wrong_tool", "invalid_output"]
STOP = set("a an the of to in on for and or is are be with by from at as it this that what which who how do does i me my "
           "you your can could would please get find give show tell list about want need some any".split())


def stable_hash(s: str, salt: str = "paper1") -> int:
    return int(hashlib.sha256(f"{salt}:{s}".encode()).hexdigest()[:12], 16)


def tokens(s: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "")
    return [w for w in re.findall(r"[a-z0-9]+", s.lower().replace("_", " ").replace(".", " ")) if w not in STOP]


def norm_name(n: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (n or "").lower())


class Router(Protocol):
    """Specialized tool router: no execution, no arguments, no answer text."""
    name: str

    def route(self, request: str, candidates: list[dict]) -> str: ...


def parse_output(text: str, candidates: list[dict]) -> str:
    """Map raw model text to NO_CALL / a candidate tool_id / INVALID. Exact match after stripping quotes,
    whitespace and a trailing period; a single candidate id or NO_CALL appearing alone on the first line also counts.
    Anything else (several ids, names instead of ids, free text) is INVALID."""
    ids = {c["tool_id"] for c in candidates}
    t = (text or "").strip()
    first = t.splitlines()[0].strip() if t else ""
    cand = first.strip("`'\" .:").strip()
    if cand.upper() == NO_CALL:
        return NO_CALL
    if cand in ids:
        return cand
    found = [i for i in ids if re.search(rf"(?<![A-Za-z0-9_]){re.escape(i)}(?![A-Za-z0-9_])", first)]
    has_nc = re.search(r"\bNO_CALL\b", first) is not None
    if len(found) == 1 and not has_nc:
        return found[0]
    if has_nc and not found:
        return NO_CALL
    return "INVALID"


def outcome(pred: str, ex: dict) -> str:
    gold = ex["gold"]
    ids = {c["tool_id"] for c in ex["candidates"]}
    if pred != NO_CALL and pred not in ids:
        return "invalid_output"
    if ex["label"] == "no_call":
        return "correct_no_call" if pred == NO_CALL else "unnecessary_call"
    if pred == NO_CALL:
        return "missed_call"
    return "correct_tool" if pred in gold else "wrong_tool"


def wilson(k, n):
    if not n:
        return [None, None]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def metrics(examples: list[dict], preds: dict) -> dict:
    """Joint routing accuracy and the secondary metrics; mutually exclusive outcome counts."""
    oc = Counter()
    for ex in examples:
        oc[outcome(preds[ex["id"]], ex)] += 1
    n = len(examples)
    n_nc = sum(ex["label"] == "no_call" for ex in examples)
    n_tool = n - n_nc
    called = oc["unnecessary_call"] + oc["correct_tool"] + oc["wrong_tool"]   # valid tool ids output
    correct = oc["correct_no_call"] + oc["correct_tool"]
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {
        "n": n, "n_tool": n_tool, "n_no_call": n_nc,
        "joint_accuracy": r(correct, n), "joint_accuracy_ci95": wilson(correct, n),
        "no_call_accuracy": r(oc["correct_no_call"], n_nc),
        "tool_selection_accuracy": r(oc["correct_tool"], n_tool),          # correct id among tool-required
        "tool_call_precision": r(oc["correct_tool"], called),               # correct id among outputs that are ids
        "tool_call_recall": r(oc["correct_tool"] + oc["wrong_tool"], n_tool),  # any call on tool-required
        "false_positive_call_rate": r(oc["unnecessary_call"], n_nc),
        "false_negative_call_rate": r(oc["missed_call"], n_tool),
        "wrong_tool_rate": r(oc["wrong_tool"], n_tool),
        "invalid_output_rate": r(oc["invalid_output"], n),
        "outcomes": {k: oc.get(k, 0) for k in OUTCOMES},
    }


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.avg = sum(map(len, docs)) / max(1, self.N)
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(d) for d in docs]
        self.inv: dict = {}
        for i, d in enumerate(self.tf):
            for w in d:
                self.inv.setdefault(w, []).append(i)

    def score_doc(self, q: list[str], i: int) -> float:
        tf, L = self.tf[i], len(self.docs[i])
        s = 0.0
        for w in set(q):
            f = tf.get(w)
            if f:
                s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return s

    def top(self, q: list[str], k: int) -> list[tuple[int, float]]:
        cand = {i for w in set(q) for i in self.inv.get(w, ())}
        sc = sorted(((i, self.score_doc(q, i)) for i in cand), key=lambda x: -x[1])
        return sc[:k]
