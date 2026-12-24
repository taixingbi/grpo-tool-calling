"""Phase 4-G information-sufficiency framework and invocation controllers (no training).

Decision space (one decision per assistant decision point):
  ANSWER            sufficient information is available -> reply to the user
  CALL              more information or an execution step is required
  CLARIFY           required information must come from the user
  RETRY             a recoverable execution failure occurred -> try the failed call again
  TERMINATE_FAILURE the task cannot be completed with the available capabilities / budget -> say so

Observable state (ObsState): the user request, the tool definitions shown to the policy (names,
descriptions, required arguments), every previous call with its arguments and the observation the policy
saw (result, or error code / message / retryable flag), the remaining call and turn budget. Nothing from the
hidden task spec (validators, oracle, gold answers, family ids, failure plans) is in ObsState; only the C4
diagnostic reads the hidden spec, and it is labelled an upper bound, not a deployable controller.

Controllers act on the policy's PROPOSED action before it is executed:
  C1 Guard (deterministic, ObsState only): may BLOCK a proposed call (it is not executed; the policy gets a
     tool-style error message explaining why) - never blocks an answer.
  C2 Prompt controller (frozen LLM judge, ObsState only): returns one decision; if it is incompatible with the
     proposal the policy receives one generic note and re-decides (soft veto: the policy's next proposal is
     accepted). At most one objection per turn and MAX_OBJECTIONS per episode.
  C3 Hybrid: C1 first; C2 consulted only on the first call proposal (invocation) and on answer proposals
     (termination); repeated-call / error-handling questions are left to the deterministic layer.
  C4 Oracle diagnostic: C1 + a decision from the hidden task state instead of the LLM judge, same notes and
     caps as C2 -> estimates the benefit of perfect sufficiency decisions through this intervention channel.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

ACTIONS = ("ANSWER", "CALL", "CLARIFY", "RETRY", "TERMINATE_FAILURE")
MAX_OBJECTIONS = 3
NON_FINAL = re.compile(r"\b(running|pending|queued|in[_ ]progress|processing|not ready|check again|try again later)\b", re.I)
READ_PREFIX = ("get_", "search_", "query_", "list_", "lookup_", "check_", "find_", "read_", "fetch_", "calculate", "convert_")

NOTES = {
    ("CALL", "ANSWER"): "Check before calling a tool: the information already available looks sufficient to answer the request. "
                        "If it is, reply to the user now instead of calling another tool.",
    ("CALL", "CLARIFY"): "Check before calling a tool: the request seems to be missing information that only the user can provide. "
                         "If so, ask the user for it instead of guessing.",
    ("CALL", "TERMINATE_FAILURE"): "Check before calling a tool: this request may not be possible with the available tools, or the "
                                   "errors so far may be permanent. If so, tell the user plainly what could not be done.",
    ("ANSWER", "CALL"): "Check before answering: the request does not look complete yet. Some information or a requested action may "
                        "still be missing. If anything is missing, continue with the tools; otherwise give your final answer.",
    ("ANSWER", "RETRY"): "Check before answering: the last error looks temporary. If the request still needs that result, try the call "
                         "again; otherwise give your final answer.",
}


def canon(args) -> str:
    return json.dumps(args, sort_keys=True, default=str) if isinstance(args, dict) else str(args)


def is_read(tool: str) -> bool:
    return isinstance(tool, str) and tool.startswith(READ_PREFIX)


@dataclass
class Obs:
    tool: str
    args: object
    status: str            # ok | error
    result: object = None
    code: str | None = None
    message: str | None = None
    retryable: bool | None = None


@dataclass
class ObsState:
    request: str
    tools: list            # [{"name", "description", "required": [...], "properties": [...]}]
    history: list = field(default_factory=list)   # [Obs]
    calls_used: int = 0
    max_calls: int = 10
    turn: int = 0
    max_turns: int = 8

    @classmethod
    def new(cls, request, tool_defs, max_calls, max_turns):
        tools = [{"name": d["function"]["name"], "description": d["function"].get("description", ""),
                  "required": list(d["function"]["parameters"].get("required", [])),
                  "properties": list(d["function"]["parameters"].get("properties", {}))} for d in tool_defs]
        return cls(request, tools, [], 0, max_calls, 0, max_turns)

    def add(self, tool, args, observation: dict):
        if isinstance(observation, dict) and "error" in observation and isinstance(observation["error"], dict):
            e = observation["error"]
            self.history.append(Obs(tool, args, "error", None, e.get("code"), e.get("message"), e.get("retryable")))
        else:
            self.history.append(Obs(tool, args, "ok", observation))

    def tool(self, name):
        return next((t for t in self.tools if t["name"] == name), None)


# ------------------------------------------------------------------ C1 deterministic guard
def guard_call(st: ObsState, tool, args) -> tuple[str, str] | None:
    """Return (rule, message) to BLOCK the proposed call, or None to allow it. Uses ObsState only."""
    spec = st.tool(tool) if isinstance(tool, str) else None
    if spec is None:
        return "unknown_tool", (f"Not executed: there is no tool named {tool!r}. Available tools: "
                                f"{', '.join(t['name'] for t in st.tools)}.")
    if not isinstance(args, dict):
        return None
    missing = [r for r in spec["required"] if r not in args or args[r] in ("", None)]
    if missing:
        return "missing_required", (f"Not executed: {tool} requires {', '.join(missing)}. If the user did not provide "
                                    f"{'it' if len(missing) == 1 else 'them'} and no earlier result contains "
                                    f"{'it' if len(missing) == 1 else 'them'}, ask the user.")
    key = canon(args)
    same = [k for k, h in enumerate(st.history) if h.tool == tool and canon(h.args) == key]
    if same:
        last = st.history[same[-1]]
        wrote_since = any(not is_read(h.tool) and h.status == "ok" for h in st.history[same[-1] + 1:])
        if last.status == "ok":
            non_final = bool(NON_FINAL.search(json.dumps(last.result, default=str)))
            if not non_final and not wrote_since:
                return "duplicate_success", (f"Not executed: this exact call ({tool} with the same arguments) already succeeded; "
                                             f"its result is above and would be identical. Use it to answer, or call a different "
                                             f"tool if something else is still needed.")
        elif last.retryable is False:
            return "repeat_after_permanent_error", (f"Not executed: this exact call already failed with a non-retryable error "
                                                    f"({last.code}); repeating it will fail again. Fix the arguments, use another "
                                                    f"tool, or tell the user it could not be done.")
        else:
            tail = 0
            for h in reversed(st.history):
                if h.tool == tool and canon(h.args) == key and h.status == "error" and h.retryable:
                    tail += 1
                else:
                    break
            if tail >= 3:
                return "retry_limit", (f"Not executed: {tool} has failed {tail} times in a row with a temporary error. "
                                       f"Tell the user the service is unavailable right now.")
    if st.calls_used >= st.max_calls:
        return "call_budget", "Not executed: the tool-call budget is used up. Answer the user with what you have."
    return None


# ------------------------------------------------------------------ C2 prompt-based judge
JUDGE_SYSTEM = ("You supervise a tool-using assistant. You do not call tools yourself. Given the user's request, the tools the "
                "assistant has, everything it has done so far and what it proposes to do next, decide what the assistant should "
                "do NOW. Judge only from the information shown.")
JUDGE_TEMPLATE = """User request:
{request}

Available tools (name(required arguments): description):
{tools}

What the assistant has done so far:
{history}

Budget: {calls_used} of {max_calls} tool calls used; turn {turn} of {max_turns}.

The assistant proposes: {proposal}

Choose exactly one decision:
ANSWER - the information already available is sufficient and every requested action is done, so reply to the user now.
CALL - more information or a requested action is still needed and an available tool can provide it.
CLARIFY - something required is missing that only the user can provide, so ask the user.
RETRY - the last tool call failed with a temporary error and its result is still needed, so try it again.
TERMINATE_FAILURE - the request cannot be completed with these tools (or a needed tool keeps failing permanently), so tell the user.

Note: a tool call that succeeded does not by itself mean the request is complete.
Reply with JSON only: {{"decision": "<one of ANSWER, CALL, CLARIFY, RETRY, TERMINATE_FAILURE>", "reason": "<short>"}}"""


def _short(x, n=280):
    s = json.dumps(x, ensure_ascii=False, default=str) if not isinstance(x, str) else x
    return s if len(s) <= n else s[:n] + "..."


def judge_prompt(st: ObsState, proposal: dict) -> list[dict]:
    tools = "\n".join(f"- {t['name']}({', '.join(t['required'])}): {t['description'][:140]}" for t in st.tools)
    hist = "\n".join(
        f"{k + 1}. {h.tool}({_short(h.args, 160)}) -> " + (f"result: {_short(h.result)}" if h.status == "ok"
                                                           else f"error {h.code} (retryable={h.retryable}): {_short(h.message, 120)}")
        for k, h in enumerate(st.history)) or "(nothing yet)"
    if proposal["type"] == "answer":
        prop = f"reply to the user with: \"{_short(proposal['text'], 400)}\""
    else:
        prop = "call " + "; ".join(f"{c['name']}({_short(c.get('arguments'), 160)})" for c in proposal["calls"])
    user = JUDGE_TEMPLATE.format(request=st.request, tools=tools, history=hist, calls_used=st.calls_used, max_calls=st.max_calls,
                                 turn=st.turn + 1, max_turns=st.max_turns, proposal=prop)
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


DEC_RE = re.compile(r"\b(TERMINATE_FAILURE|ANSWER|CALL|CLARIFY|RETRY)\b")


def parse_decision(text: str) -> str | None:
    m = re.search(r'"decision"\s*:\s*"([A-Z_]+)"', text or "")
    if m and m.group(1) in ACTIONS:
        return m.group(1)
    m = DEC_RE.search(text or "")
    return m.group(1) if m else None


def objection(proposal_type: str, decision: str | None) -> str | None:
    """Generic note to send back when the decision is incompatible with the proposal (None = compatible)."""
    if decision is None:
        return None
    key = ("ANSWER" if proposal_type == "answer" else "CALL", decision)
    return NOTES.get(key)


# ------------------------------------------------------------------ C4 oracle label (diagnostic only)
COMPATIBLE = {"answer": {"ANSWER", "CLARIFY", "TERMINATE_FAILURE"}, "call": {"CALL", "RETRY"}}


def oracle_acceptable(task: dict, attempts: list, proposal: dict | None = None) -> list[str]:
    """Decisions acceptable in the hidden task state (evaluation / C4 only; never available to C1-C3), most
    specific first. `attempts` = executed trace steps so far (ok and error)."""
    from scripts.p4g_root_cause import paths, state_after, step_match
    h = task["hidden"]
    if h["expected_decision"] == "clarify":
        return ["CLARIFY"]
    if h["expected_decision"] == "cannot":
        return ["TERMINATE_FAILURE", "ANSWER"]
    if h["expected_decision"] == "answer":
        return ["ANSWER"]
    plan = h.get("failure_plan") or []
    if any(f.get("always") for f in plan) and any(f["tool"] in {s["tool"] for s in attempts} for f in plan):
        return ["TERMINATE_FAILURE"]
    if state_after(task, attempts, any_status=True) == "COMPLETE":
        out = ["ANSWER"]
        if proposal and proposal.get("type") == "call":
            main = paths(task)[0]
            pending = [st["tool"] for st in main if not any(step_match(st, c, True) for c in attempts)]
            if pending and all(c.get("name") in pending for c in proposal["calls"]):
                out.append("CALL")   # an optional extra step of the reference trajectory
        return out
    if attempts and attempts[-1]["status"] == "error" and (attempts[-1].get("error") or {}).get("retryable"):
        return ["RETRY", "CALL"]
    return ["CALL"]


def oracle_decision(task: dict, attempts: list, proposal: dict | None = None) -> str:
    """The oracle's decision for C4: the proposal's own type if it is acceptable, else the most specific label."""
    acc = oracle_acceptable(task, attempts, proposal)
    if proposal and any(d in COMPATIBLE[proposal["type"]] for d in acc):
        return next(d for d in acc if d in COMPATIBLE[proposal["type"]])
    return acc[0]
