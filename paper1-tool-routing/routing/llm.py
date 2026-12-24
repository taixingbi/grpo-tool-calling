"""LLM routers (frozen models served by vLLM) and robustness variants.

Prompt modes
  zero    routing instruction + candidate list ("<tool_id>: <name> - <description>") + request -> one Tool ID or NO_CALL
  few     the same with 3 fixed demonstrations from the TRAINING split (2 tool, 1 NO_CALL), chosen once by a fixed seed
  native  historical reference only: candidates rendered as native function definitions (no parameters) in the Qwen
          tool-calling template; a <tool_call> with a candidate NAME maps to that candidate's Tool ID (names are unique
          within an item), no call -> NO_CALL. Used for Base / E2 / T3s43 checkpoints trained on that format.
"""
from __future__ import annotations

import copy
import json
import random
import re

from .core import NO_CALL, parse_output

SYSTEM = ("You are a tool router. You receive a user request and a list of available tools. Decide whether one of the "
          "available tools should be called to handle the request. If yes, answer with exactly that tool's ID. If none "
          "of the tools is appropriate, answer NO_CALL. Do not answer the request, do not explain, and do not write "
          "arguments: output only one Tool ID or NO_CALL.")


def tool_lines(ex, max_desc=400):
    return "\n".join(f"- {c['tool_id']}: {c['name']} - {c['description'][:max_desc]}" for c in ex["candidates"])


def user_msg(ex):
    return f"Available tools:\n{tool_lines(ex)}\n\nUser request: {ex['request']}\n\nAnswer with one Tool ID from the list or NO_CALL."


def gold_answer(ex):
    return ex["gold"][0]


def pick_shots(train, seed=7):
    rng = random.Random(seed)
    tools = [e for e in train if e["label"] == "tool" and len(e["candidates"]) == 10 and len(e["request"]) < 200]
    ncs = [e for e in train if e["label"] == "no_call" and e["provenance"]["nocall_kind"] == "dataset_irrelevant" and len(e["request"]) < 200]
    shots = rng.sample(tools, 2) + rng.sample(ncs, 1)
    rng.shuffle(shots)
    out = []
    for s in shots:   # keep shots short: 5 candidates (gold kept)
        s = copy.deepcopy(s)
        keep = [c for c in s["candidates"] if c["tool_id"] in s["gold"]]
        keep += [c for c in s["candidates"] if c["tool_id"] not in s["gold"]][: 5 - len(keep)]
        random.Random(s["id"]).shuffle(keep)
        s["candidates"] = keep
        out.append(s)
    return out


def messages(ex, mode, shots=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    if mode == "few":
        for s in shots:
            msgs += [{"role": "user", "content": user_msg(s)}, {"role": "assistant", "content": gold_answer(s)}]
    msgs.append({"role": "user", "content": user_msg(ex)})
    return msgs


def render(tok, ex, mode, shots=()):
    if mode == "native":
        tools = [{"type": "function", "function": {"name": c["name"], "description": c["description"],
                                                    "parameters": {"type": "object", "properties": {}}}} for c in ex["candidates"]]
        return tok.apply_chat_template([{"role": "user", "content": ex["request"]}], tools=tools, add_generation_prompt=True, tokenize=False)
    return tok.apply_chat_template(messages(ex, mode, shots), add_generation_prompt=True, tokenize=False)


CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*(</tool_call>|$)", re.S)


def parse(text, ex, mode):
    if mode != "native":
        return parse_output(text, ex["candidates"])
    m = CALL.search(text or "")
    if not m:
        return NO_CALL
    try:
        name = json.loads(m.group(1)).get("name")
    except Exception:
        nm = re.search(r'"name"\s*:\s*"([^"]+)"', m.group(1))
        name = nm.group(1) if nm else None
    hit = [c["tool_id"] for c in ex["candidates"] if c["name"] == name]
    return hit[0] if len(hit) == 1 else "INVALID"


# ------------------------------------------------------------------ robustness variants (P1-D)
def variant(ex, kind):
    """Paired variant of a benchmark item. Gold is re-derived from the gold tool's (name, description) identity."""
    e = copy.deepcopy(ex)
    gold_ids = set(ex["gold"])
    gold_pos = [i for i, c in enumerate(e["candidates"]) if c["tool_id"] in gold_ids]
    if kind == "desc_none":
        for c in e["candidates"]:
            c["description"] = ""
    elif kind == "desc_short":
        for c in e["candidates"]:
            c["description"] = " ".join(c["description"].split()[:8])
    elif kind == "id_semantic":
        seen = {}
        for c in e["candidates"]:
            base = re.sub(r"[^A-Za-z0-9_]", "_", c["name"])[:40] or "tool"
            k = seen.get(base, 0)
            seen[base] = k + 1
            c["tool_id"] = base if k == 0 else f"{base}_{k}"
    elif kind == "id_sequential":
        for i, c in enumerate(e["candidates"]):
            c["tool_id"] = f"tool_{i + 1}"
    elif kind in ("order_gold_first", "order_gold_last") and gold_pos:
        g = [c for c in e["candidates"] if c["tool_id"] in gold_ids]
        r = [c for c in e["candidates"] if c["tool_id"] not in gold_ids]
        e["candidates"] = g + r if kind == "order_gold_first" else r + g
        gold_pos = [0] if kind == "order_gold_first" else [len(e["candidates"]) - 1]
    if ex["label"] == "tool":
        if kind.startswith("id_"):
            e["gold"] = [e["candidates"][i]["tool_id"] for i in gold_pos]
    e["id"] = f"{ex['id']}::{kind}"
    e["variant"] = kind
    return e


VARIANTS = ["desc_none", "desc_short", "id_semantic", "id_sequential", "order_gold_first", "order_gold_last"]
