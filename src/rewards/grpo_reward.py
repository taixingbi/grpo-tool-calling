"""Phase 4 reward configurations R1 / R2 / R3 for execution-grounded GRPO.

All three are computed from the environment's validation record and trace (never from text alone).

  R1  = success                                                      in {0, 1}
  R2  = success * (1 + W_PROGRESS) + (1 - success) * W_PROGRESS * progress
  R3  = R2 - penalties  (incorrect refusal, unnecessary clarification, invalid calls, unintended state change)

`progress` in [0, 1] is the share of the task's progress items that the episode achieved. Items come from
the hidden spec and are sets, so a repeated call can satisfy an item once at most:
  * evidence items   - each required retrieval (every alternative of an all-of evidence check counts once;
                       an any-of check counts once), achieved when a successful call matched it;
  * state items      - each expected write (event_created / incident_state) achieved;
  * result items     - answer_matches_result achieved (the reported value equals what the qualifying call returned);
  * argument items   - for each oracle tool, some successful call of that tool has the oracle's arguments and no
                       invented optional filter (semantic argument correctness);
  * chaining item    - multi-step tasks only: a successful call used a value that first appeared in an earlier
                       tool result, not in the prompt and not in any earlier call of the policy (correct use of
                       previous results; repeating a call cannot earn it).
A successful episode gets progress 1 by definition, so alternative valid paths are never penalized relative
to the oracle.  Ordering guarantee: min success reward = 1 + W_PROGRESS - MAX_SUCCESS_PENALTY >= 1.15 >
max failure reward = W_PROGRESS = 0.3 (unit-tested).
Cost and latency are deliberately not part of any configuration in Phase 4.

Phase 4-E adds R4 = R3 - P_filter - P_idcopy (D-051; calibrated in scripts/p4e_reward_calibration.py):
  * P_filter   (invented or incorrect optional argument) 0.05 per offending successful call, cap 0.10.
               A successful call of tool T is judged only if T appears on a reference path (oracle or any
               alternative). Each optional argument it sets must match, by value, some reference call of T
               (free-text optionals such as a search query only need the key to be used by a reference call);
               an explicitly passed schema default is allowed. Required arguments are not judged here
               (the argument progress item and the validator already do).
  * P_idcopy   (final answer copies an intermediate identifier) 0.15, failed episodes only: the answer
               contains an id value returned by a tool (a result field named "id" or "*_id") that is not in
               the prompt, not in the oracle or any alternative answer and not an expected-answer keyword.
  * R3's incorrect-refusal penalty is not applied to validated successes (a correct "can't" after a
    permanent failure, G5).
Ordering: min success R4 >= 1 + W_PROGRESS - PEN_INVALID_CAP - PEN_FILTER_CAP = 1.05 > max failure 0.3.
"""
from __future__ import annotations

import json

from src.environment.tools import TOOLS
from src.environment.validators import INVALID_CODES

W_PROGRESS = 0.3
PEN_REFUSAL = 0.3
PEN_CLARIFY = 0.2
PEN_INVALID_EACH, PEN_INVALID_CAP = 0.05, 0.15
PEN_UNINTENDED = 0.3
MAX_SUCCESS_PENALTY = PEN_INVALID_CAP  # a successful episode cannot refuse, over-clarify or change state unexpectedly
CONFIGS = ("R1", "R2", "R3")
PEN_FILTER_EACH, PEN_FILTER_CAP = 0.05, 0.10   # Phase 4-E (R4)
PEN_IDCOPY = 0.15
# optional arguments whose value is free text: judged by presence only (paraphrases are valid)
FREE_TEXT_OPTIONAL = {("search_email", "query"), ("search_calendar", "query"), ("update_incident", "note")}
CONFIGS_P4E = CONFIGS + ("R4",)


def _attempts(trace):
    return [s for s in trace if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]


def _match(eff: dict, args: dict) -> bool:
    eff = eff or {}
    return all(str(eff.get(k)).strip().lower() == str(v).strip().lower() for k, v in args.items())


def progress_items(task: dict, validation: dict, trace: list[dict]) -> dict[str, bool]:
    h = task["hidden"]
    ok = [s for s in _attempts(trace) if s["status"] == "ok"]
    items: dict[str, bool] = {}
    for i, c in enumerate(h["checks"]):
        t = c["type"]
        if t == "evidence":
            pool = ok + ([s for s in trace if s["status"] == "error" and s["error"]["code"] == "NOT_FOUND"]
                         if c.get("include_not_found") else [])
            alts = c.get("all_of")
            if alts:
                for j, a in enumerate(alts):
                    items[f"evidence{i}.{j}"] = any(s["tool"] == a["tool"] and _match(s["effective_arguments"], a.get("args", {})) for s in pool)
            else:
                items[f"evidence{i}"] = any(s["tool"] == a["tool"] and _match(s["effective_arguments"], a.get("args", {}))
                                            for a in c["any_of"] for s in pool)
        elif t in ("event_created", "incident_state", "answer_matches_result"):
            # same order as the validator emits them; the validator record holds the verdict
            verdicts = [x for x in validation["checks"] if x["name"] == t]
            k = sum(1 for cc in h["checks"][:i] if cc["type"] == t)
            items[f"{t}{i}"] = bool(verdicts[k]["passed"]) if k < len(verdicts) else False
    for st in h["oracle"]["steps"]:
        tool = st["tool"]
        if tool not in TOOLS or f"args:{tool}" in items:
            continue
        defaults = {k for k, sp in TOOLS[tool].parameters["properties"].items() if "default" in sp}
        items[f"args:{tool}"] = any(
            s["tool"] == tool and _match(s["effective_arguments"], st["arguments"])
            and not [k for k in (s["effective_arguments"] or {}) if k not in st["arguments"] and k not in defaults]
            for s in ok)
    if h["multi_step"]:
        prompt = task["prompt"].lower()
        chained = False
        used: set = set()  # values the policy already put in earlier calls do not count as "from a result"
        for n, s in enumerate(ok):
            earlier = " ".join(json.dumps(x["result"]).lower() for x in ok[:n])
            vals = []
            for v in (s["arguments"] or {}).values() if isinstance(s["arguments"], dict) else []:
                vals += [str(x).strip().lower() for x in (v if isinstance(v, list) else [v])]
            for xs in vals:
                if len(xs) >= 4 and xs in earlier and xs not in prompt and xs not in used:
                    chained = True
            used.update(vals)
        items["chaining"] = chained
    return items


def _norm(v) -> str:
    return json.dumps(v, sort_keys=True).strip().lower() if isinstance(v, (list, dict)) else str(v).strip().lower()


def reference_calls(task: dict) -> dict[str, list[dict]]:
    """tool -> argument dicts of every call on the oracle path and on every alternative path."""
    h = task["hidden"]
    out: dict[str, list[dict]] = {}
    for steps in [h["oracle"]["steps"]] + [a["steps"] for a in h.get("alternatives", [])]:
        for st in steps:
            out.setdefault(st["tool"], []).append(st.get("arguments") or {})
    return out


def invented_optional_calls(task: dict, trace: list[dict]) -> list[dict]:
    """Successful calls that set an optional argument no reference call of that tool sets to that value."""
    refs = reference_calls(task)
    bad = []
    for s in _attempts(trace):
        tool = s["tool"]
        if s["status"] != "ok" or tool not in refs or tool not in TOOLS or not isinstance(s["arguments"], dict):
            continue
        schema = TOOLS[tool].parameters
        required = set(schema.get("required", []))
        props = schema["properties"]
        offending = []
        for k, v in s["arguments"].items():
            if k in required:
                continue
            if "default" in props.get(k, {}) and _norm(v) == _norm(props[k]["default"]):
                continue  # explicit default: harmless
            if (tool, k) in FREE_TEXT_OPTIONAL and any(k in r for r in refs[tool]):
                continue  # free-text optional (e.g. a search query): any wording is fine if the reference uses the key
            if any(k in r and _norm(r[k]) == _norm(v) for r in refs[tool]):
                continue  # grounded in a reference call
            offending.append(k)
        if offending:
            bad.append({"i": s.get("i"), "tool": tool, "keys": offending})
    return bad


def _ids_in(obj, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (k == "id" or k.endswith("_id")) and isinstance(v, (str, int)) and len(str(v)) >= 3:
                out.add(str(v))
            _ids_in(v, out)
    elif isinstance(obj, list):
        for x in obj:
            _ids_in(x, out)


def copied_intermediate_ids(task: dict, trace: list[dict], answer: str | None) -> list[str]:
    """Ids returned by tools that the final answer repeats although nothing in the task expects them."""
    if not answer:
        return []
    h = task["hidden"]
    ids: set = set()
    for s in _attempts(trace):
        if s["status"] == "ok":
            _ids_in(s["result"], ids)
    expected = " ".join([task["prompt"], h["oracle"]["answer"] or ""] + [a.get("answer") or "" for a in h.get("alternatives", [])])
    for c in h["checks"]:
        for key in ("any_of", "all_of"):
            if c.get("type", "").startswith("answer") and isinstance(c.get(key), list):
                expected += " " + " ".join(str(x) for x in c[key])
    expected = expected.lower()
    a = answer.lower()
    return sorted(i for i in ids if i.lower() in a and i.lower() not in expected)


def incorrect_refusal(task, validation, trace) -> bool:
    h = task["hidden"]
    return (h["expected_decision"] == "tool" and validation["decision"] == "cannot"
            and not [s for s in _attempts(trace) if s["status"] == "ok" and s["tool"] in h["required_tools"]])


def unnecessary_clarification(task, validation, trace) -> bool:
    h = task["hidden"]
    req = set(h["required_tools"])
    okt = {s["tool"] for s in _attempts(trace) if s["status"] == "ok"}
    return h["expected_decision"] == "tool" and validation["asked_question"] and not (req & okt if req else okt)


def reward(task: dict, validation: dict, trace: list[dict], answer: str | None = None) -> dict:
    """All configurations (R1-R3, and R4 from Phase 4-E) plus their components for one episode.
    `answer` is the final answer text (needed by R4's intermediate-id term; R1-R3 do not use it)."""
    succ = int(validation["success"])
    items = progress_items(task, validation, trace)
    prog = 1.0 if succ else (sum(items.values()) / len(items) if items else 0.0)
    r1 = float(succ)
    r2 = succ * (1 + W_PROGRESS) + (1 - succ) * W_PROGRESS * prog
    att = _attempts(trace)
    n_invalid = sum(1 for s in att if s["status"] == "error" and s["error"]["code"] in INVALID_CODES)
    pens = {"incorrect_refusal": PEN_REFUSAL if incorrect_refusal(task, validation, trace) else 0.0,
            "unnecessary_clarification": PEN_CLARIFY if unnecessary_clarification(task, validation, trace) else 0.0,
            "invalid_calls": min(PEN_INVALID_CAP, PEN_INVALID_EACH * n_invalid),
            "unintended_state": PEN_UNINTENDED if validation["unintended_changes"] else 0.0}
    r3 = r2 - sum(pens.values())
    inv = invented_optional_calls(task, trace)
    cop = [] if succ else copied_intermediate_ids(task, trace, answer)
    pens4 = {"invented_optional": min(PEN_FILTER_CAP, PEN_FILTER_EACH * len(inv)),
             "intermediate_id_copy": PEN_IDCOPY if cop else 0.0}
    # R4 also drops R3's refusal penalty on validated successes (G5: the correct answer to a permanent backend
    # failure is a "can't", which R3 counted as an incorrect refusal; min success R3 = 1.0 in P4-A)
    refusal_refund = pens["incorrect_refusal"] if succ else 0.0
    r4 = r3 + refusal_refund - sum(pens4.values())
    return {"R1": r1, "R2": round(r2, 6), "R3": round(r3, 6), "R4": round(r4, 6), "success": succ, "progress": round(prog, 6),
            "items": items, "n_items": len(items), "penalties": pens, "penalties_r4": pens4, "n_invalid": n_invalid,
            "invented_optional": inv, "copied_ids": cop}


def advantages(rewards: list[float], mode: str = "center", eps: float = 1e-6, std_floor: float = 0.0) -> list[float]:
    """Group-relative advantages. 'center': r - mean (keeps reward units, so a success/failure gap
    outweighs a small progress gap); 'std': (r - mean) / max(std, std_floor) + eps (classic GRPO)."""
    n = len(rewards)
    m = sum(rewards) / n
    if mode == "center":
        return [r - m for r in rewards]
    sd = (sum((r - m) ** 2 for r in rewards) / n) ** 0.5
    return [(r - m) / (max(sd, std_floor) + eps) for r in rewards]

