"""Paper 1 / PT-R1, PT-R7 (D-078): item tags for the generalisation and shortcut analysis (CPU, deterministic).

Tags per evaluation item (dev / test / confirm):
  func_tier     unseen-tool items: maximum token Jaccard between the gold tool's description and any TRAINING tool
                description -> "alias" (>= 0.5, the frozen gold_alias_of_train_tool tag), "near" (0.3-0.5), "novel" (< 0.3).
                "novel" approximates genuinely unseen functionality; "alias" = an unseen name for a trained function.
  name_similar  unseen-tool items: gold name token Jaccard >= 0.5 with some training tool name
  lex_top1      lexical router decision: the candidate with the highest per-item BM25 score of (name + description)
                against the request (k1 1.2, b 0.75, idf over the item's candidates); tool items only
  lex_agrees    lex_top1 == gold (keyword matching alone would be right)
  nocall_kind   NO_CALL provenance: "irrelevant" (dataset irrelevance: source label) or "gold_removed" (rule-checked removal)
  region        confirm only: "reserved" or "train_region" (rows never trained on)
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.core import tokens  # noqa: E402

PT = ROOT / "data/processed/pt"


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


@lru_cache(maxsize=1)
def train_tools():
    descs, names = set(), set()
    for s in ("train_sft", "train_grpo"):
        for e in map(json.loads, open(PT / f"{s}.jsonl")):
            for c in e["candidates"]:
                descs.add(c["description"])
                names.add(c["name"])
    return [frozenset(tokens(d)) for d in descs], [frozenset(tokens(n.replace("_", " "))) for n in names]


def bm25_top1(ex):
    docs = [tokens(c["name"].replace("_", " ") + " " + c["description"]) for c in ex["candidates"]]
    q = tokens(ex["request"])
    N = len(docs)
    avg = sum(map(len, docs)) / max(1, N)
    df = Counter(t for d in docs for t in set(d))
    best, bi = -1.0, None
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / max(1e-9, avg)))
        if s > best:
            best, bi = s, i
    return ex["candidates"][bi]["tool_id"] if bi is not None and best > 0 else None


def tag(ex, reserved_pids=None):
    t = {"track": ex["track"], "label": ex["label"], "k": ex["k"], "subtype": ex.get("subtype")}
    if ex["label"] == "tool":
        g = next(c for c in ex["candidates"] if c["tool_id"] in ex["gold"])
        t["lex_top1"] = bm25_top1(ex)
        t["lex_agrees"] = t["lex_top1"] == g["tool_id"]
        if ex["track"] == "unseen_tool":
            D, Nm = train_tools()
            d = frozenset(tokens(g["description"]))
            m = max((jac(d, x) for x in D), default=0.0)
            t["func_max_jaccard"] = round(m, 3)
            t["func_tier"] = "alias" if m >= 0.5 else ("near" if m >= 0.3 else "novel")
            nm = frozenset(tokens(g["name"].replace("_", " ")))
            t["name_similar"] = any(jac(nm, x) >= 0.5 for x in Nm)
            assert (m >= 0.5) == bool(ex["provenance"].get("gold_alias_of_train_tool")), ex["id"]
    else:
        t["nocall_kind"] = "gold_removed" if ex["provenance"].get("nocall_kind") == "gold_removed_checked" else "irrelevant"
    if reserved_pids is not None:
        t["region"] = "reserved" if ex["provenance"]["pid"] in reserved_pids else "train_region"
    return t


def tags_for(split):
    reserved = None
    if split == "confirm":
        reserved = set(json.load(open(ROOT / "data/processed/paper1/bench/paper2_reserved_pids.json"))["pids"])
    return {e["id"]: tag(e, reserved) for e in map(json.loads, open(PT / f"{split}.jsonl"))}
