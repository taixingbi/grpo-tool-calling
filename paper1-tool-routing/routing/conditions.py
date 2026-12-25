"""P1-E prompt conditions for frozen LLM routers (no training). Every condition sees the same request and the same
candidate tools (ids, names, descriptions); only the interface changes.

  cond        template           identifier the model writes   NO_CALL expressed as        purpose
  R_id        routing list       opaque Tool ID                 the token NO_CALL           original P1-C routing prompt
  R_id_nc     routing list       opaque Tool ID                 NO_CALL (explicit decision) P1-E1 explicit NO_CALL prompting
  R_id_pn     routing list       opaque Tool ID                 NO_CALL                     P1-E3 position-neutral prompting
  R_name      routing list       tool NAME                      NO_CALL                     P1-E2 name vs opaque id
  RJ_name     routing + JSON     tool NAME                      NO_CALL                     P1-E2 native schema rendering
  N_name      Qwen tool template tool NAME in <tool_call>       no <tool_call>              original P1-C native format
  N_id        Qwen tool template opaque Tool ID in <tool_call>  no <tool_call>              P1-E2 native, opaque id
  N_name_nc   Qwen tool template tool NAME in <tool_call>       no <tool_call> (explicit)   P1-E1 explicit NO_CALL, native

Two requests per (item, condition), both greedy (temperature 0):
  A  unconstrained generation with the top-20 first-token log-probabilities -> greedy decision and P(call) / P(NO_CALL)
  B  forced tool choice: generation constrained (vLLM structured outputs, `choice`) to the candidate identifiers; for
     native conditions the prompt is extended with the call prefix  <tool_call>\\n{"name": "  -> best tool if a call
     is made, and its constrained sequence log-probability
Identifiers are mapped back to Tool IDs; scoring is always on the Tool ID.
"""
from __future__ import annotations

import json
import math
import re

from .core import NO_CALL, parse_output
from .llm import SYSTEM, tool_lines

CONDITIONS = ["R_id", "R_id_nc", "R_id_pn", "R_name", "RJ_name", "N_name", "N_id", "N_name_nc"]
NATIVE = {"N_name", "N_id", "N_name_nc"}
NC_RULE = (" First decide whether any listed tool can directly perform what the user asks. Many requests cannot be "
           "handled by any of the listed tools (the request may need a different tool, or no tool at all); then the "
           "correct answer is NO_CALL. Answer with a tool only if it clearly fits the request.")
PN_RULE = (" The tools are listed in an arbitrary order: their position carries no information, so consider every tool "
           "equally before deciding.")
SYSTEM_NAME = SYSTEM.replace("answer with exactly that tool's ID", "answer with exactly that tool's name") \
                    .replace("output only one Tool ID or NO_CALL", "output only one tool name or NO_CALL")
NATIVE_NC = ("You are a helpful assistant. Call one of the tools only if it can directly perform the user's request. If "
             "none of the tools fits the request, do not call any tool and reply with exactly NO_CALL.")
CALL_PREFIX = '<tool_call>\n{"name": "'


def identifiers(ex, cond):
    """identifier string per candidate (unique within the item) -> tool_id"""
    if cond in ("R_id", "R_id_nc", "R_id_pn", "N_id"):
        return {c["tool_id"]: c["tool_id"] for c in ex["candidates"]}
    out = {}
    for c in ex["candidates"]:
        n, k = c["name"], 2
        while n in out:
            n, k = f"{c['name']}_{k}", k + 1
        out[n] = c["tool_id"]
    return out


def _routing_user(ex, cond, idmap):
    inv = {v: k for k, v in idmap.items()}
    if cond == "RJ_name":
        tools = "\n".join(json.dumps({"type": "function", "function": {"name": inv[c["tool_id"]], "description": c["description"]}})
                          for c in ex["candidates"])
        return f"Available tools (JSON):\n{tools}\n\nUser request: {ex['request']}\n\nAnswer with one tool name from the list or NO_CALL."
    if cond == "R_name":
        lines = "\n".join(f"- {inv[c['tool_id']]}: {c['description'][:400]}" for c in ex["candidates"])
        return f"Available tools:\n{lines}\n\nUser request: {ex['request']}\n\nAnswer with one tool name from the list or NO_CALL."
    return f"Available tools:\n{tool_lines(ex)}\n\nUser request: {ex['request']}\n\nAnswer with one Tool ID from the list or NO_CALL."


def render(tok, ex, cond):
    idmap = identifiers(ex, cond)
    if cond in NATIVE:
        inv = {v: k for k, v in idmap.items()}
        tools = []
        for c in ex["candidates"]:
            desc = c["description"] if cond != "N_id" else f"{c['name']}: {c['description']}"
            tools.append({"type": "function", "function": {"name": inv[c["tool_id"]], "description": desc,
                                                           "parameters": {"type": "object", "properties": {}}}})
        msgs = ([{"role": "system", "content": NATIVE_NC}] if cond == "N_name_nc" else []) + [{"role": "user", "content": ex["request"]}]
        return tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    sys_ = SYSTEM_NAME if cond in ("R_name", "RJ_name") else SYSTEM
    if cond == "R_id_nc":
        sys_ += NC_RULE
    if cond == "R_id_pn":
        sys_ += PN_RULE
    msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": _routing_user(ex, cond, idmap)}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


CALL = re.compile(r"<tool_call>\s*\{.*?\"name\"\s*:\s*\"([^\"]+)\"", re.S)


def parse_greedy(text, ex, cond):
    """unconstrained output -> NO_CALL / tool_id / INVALID"""
    idmap = identifiers(ex, cond)
    if cond in NATIVE:
        m = CALL.search(text or "")
        if not m:
            return NO_CALL      # answered without calling (N_name_nc: usually the literal NO_CALL)
        return idmap.get(m.group(1), "INVALID")
    if cond in ("R_name", "RJ_name"):
        pseudo = [{"tool_id": k} for k in idmap]
        p = parse_output(text, pseudo)
        return p if p in (NO_CALL, "INVALID") else idmap[p]
    return parse_output(text, ex["candidates"])


def first_token_probs(top: dict, ex, cond):
    """P(call), P(NO_CALL), P(other) from the top-20 first-token log-probs of request A (raw distribution).
    Routing conditions: a first token is a call token if it is a prefix of some identifier, a NO_CALL token if it is a
    prefix of "NO_CALL" (shared prefixes are split evenly). Native: call = the <tool_call> token; everything else
    (direct reply, NO_CALL) is no call."""
    if not top:
        return None, None, None
    p = {k: math.exp(v) for k, v in top.items()}
    if cond in NATIVE:
        pc = sum(v for k, v in p.items() if k.strip() == "<tool_call>")
        return pc, 1 - pc, 0.0
    ids = list(identifiers(ex, cond))
    pc = pn = 0.0
    for k, v in p.items():
        s = k.strip()
        if not s:
            continue
        a = any(i.startswith(s) for i in ids)
        b = NO_CALL.startswith(s)
        if a and b:
            pc += v / 2
            pn += v / 2
        elif a:
            pc += v
        elif b:
            pn += v
    return pc, pn, max(0.0, 1 - pc - pn)
