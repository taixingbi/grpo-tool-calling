"""Controlled multi-turn episodes (Phase 4-G): run_episode + an invocation controller.

Identical to src/environment/rollout.run_episode when controller == "c0" (same prompt, same tool list, same
EnvConfig budgets, same parsing and termination). With a controller, every proposed action passes through it
before execution:
  * a BLOCKED call (C1 guard) is not executed and does not use the environment's call budget; the policy sees
    its own call followed by a tool message {"error": {"code": "CONTROLLER_BLOCKED", "rule", "message"}}. The
    turn is consumed (blocked turns count against max_turns like any other turn).
  * an OBJECTION (C2/C3/C4) discards the proposal and appends a user-role note; the policy re-decides within the
    same turn (an extra generation, recorded as controller overhead). At most one objection per turn and
    MAX_OBJECTIONS per episode; the policy's second proposal is accepted (soft veto).
  * a call proposed on the last allowed turn is blocked by the guard and the policy gets ONE extra generation to
    answer (budget rule); if it still calls, the episode ends with max_turns as before.
    guard_version "v1" (Phase 4-G, as registered and run) grants that extra generation only when the last-turn block's
    rule was `final_turn`; a call blocked on the last turn by another rule (e.g. repeat_after_permanent_error)
    pre-empted it and the episode ended without an answer (documented P4-G flaw). "v2" (default from Phase 4-H)
    grants it after ANY guard block on the last turn and tells the policy that it is the last step.
Controller LLM calls (C2/C3) go to a separate frozen judge model; their tokens and latency are logged per episode.
"""
from __future__ import annotations

import json
import time

from src.environment.env import EnvConfig, TaskStore, ToolEnv
from src.environment.rollout import initial_messages, render
from src.evaluation.parser import parse_tool_calls

from .sufficiency import MAX_OBJECTIONS, ObsState, guard_call, judge_prompt, objection, oracle_decision, parse_decision

CONTROLLERS = ("c0", "c1", "c2", "c3", "c4")


def run_controlled_episode(store: TaskStore, task_id: str, generate, tok, controller: str = "c0", judge=None,
                           config: EnvConfig | None = None, seed: int = 0, prompt_format: str = "env",
                           guard_version: str = "v2") -> dict:
    """`judge(messages) -> (text, n_prompt_tokens, n_output_tokens, latency_s)` is required for c2/c3."""
    assert controller in CONTROLLERS
    assert guard_version in ("v1", "v2")
    cfg = config or EnvConfig()
    env = ToolEnv(store, cfg)
    pub = env.reset(task_id, seed)
    tools = env.get_available_tools()
    messages = initial_messages(pub["prompt"], prompt_format)
    st = ObsState.new(pub["prompt"], tools, cfg.max_tool_calls, cfg.max_turns)
    use_guard = controller in ("c1", "c3", "c4")
    turns, ctl = [], {"controller": controller, "guard_version": guard_version, "consults": [], "blocks": [], "objections": [], "extra_generations": 0,
                      "judge_prompt_tokens": 0, "judge_output_tokens": 0, "judge_latency_s": 0.0, "judge_parse_failures": 0}
    n_obj = 0
    t_ep = time.perf_counter()
    task = store[task_id]

    def consult(proposal, turn):
        """Return a note (objection) or None. Records the decision either way."""
        nonlocal n_obj
        if controller == "c0" or controller == "c1":
            return None
        is_call = proposal["type"] == "call"
        if controller == "c3" and is_call and st.history:   # hybrid: invocation (first call) + termination only
            return None
        if controller == "c4":
            trace = env.get_execution_trace()
            att = [s for s in trace if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]
            dec, raw = oracle_decision(task, att, proposal), None
        else:
            text, npt, nout, lat = judge(judge_prompt(st, proposal))
            ctl["judge_prompt_tokens"] += npt
            ctl["judge_output_tokens"] += nout
            ctl["judge_latency_s"] += lat
            dec, raw = parse_decision(text), text[:300]
            if dec is None:
                ctl["judge_parse_failures"] += 1
        note = objection(proposal["type"], dec)
        rec = {"turn": turn, "proposal": proposal["type"], "n_history": len(st.history), "decision": dec, "objected": False,
               "raw": raw, "proposal_tools": [c["name"] if isinstance(c["name"], str) else "?" for c in proposal.get("calls", [])]}
        if note and n_obj < MAX_OBJECTIONS:
            rec["objected"] = True
            n_obj += 1
        ctl["consults"].append(rec)
        return note if rec["objected"] else None

    for turn in range(cfg.max_turns):
        st.turn = turn
        objected_this_turn = False
        final_rescue = False
        while True:
            prompt = render(tok, messages, tools)
            n_local = len(tok(prompt, add_special_tokens=False)["input_ids"])
            if n_local > cfg.max_prompt_tokens:
                env.terminate(None, "max_prompt_tokens")
                break
            g = generate(prompt, turn, 0)
            parsed = parse_tool_calls(g.text)
            rec = {"turn": turn, "completion": g.text, "finish_reason": g.finish_reason, "n_prompt_tokens": g.n_prompt_tokens,
                   "n_output_tokens": g.n_output_tokens, "latency_s": round(g.latency_s, 4), "n_blocks": parsed.n_blocks,
                   "parse_errors": parsed.errors, "parse_flags": parsed.flags, "n_calls": len(parsed.calls)}
            proposal = ({"type": "answer", "text": g.text.strip()} if parsed.n_blocks == 0 else
                        {"type": "call", "calls": [{"name": c["name"], "arguments": c["arguments"]} for c in parsed.calls]})
            if not objected_this_turn and not final_rescue:
                note = consult(proposal, turn)
                if note:
                    objected_this_turn = True
                    ctl["objections"].append({"turn": turn, "proposal": proposal["type"]})
                    ctl["extra_generations"] += 1
                    rec["controller"] = "objection"
                    turns.append(rec)
                    messages.append({"role": "user", "content": f"[Assistant check] {note}"})
                    continue
            break
        if env.terminated:
            break
        turns.append(rec)
        if parsed.n_blocks == 0:
            env.terminate(g.text.strip(), "final_answer")
            break
        messages.append({"role": "assistant", "content": g.text})
        for err in parsed.errors:
            obs = env.record_malformed(g.text, err)
            st.add("<malformed>", None, obs)
            st.calls_used = env.n_calls
            messages.append({"role": "tool", "content": json.dumps(obs)})
        last_turn = turn == cfg.max_turns - 1
        for c in parsed.calls:
            verdict = guard_call(st, c["name"], c["arguments"]) if use_guard else None
            if use_guard and verdict is None and last_turn:
                verdict = ("final_turn", "Not executed: this is the last step available for this request. Reply to the user "
                                         "now with what you have.")
            if verdict:
                rule, msg = verdict
                if guard_version == "v2" and last_turn and rule != "final_turn":
                    msg += " This is also the last step available for this request: reply to the user now with what you have."
                ctl["blocks"].append({"turn": turn, "tool": c["name"] if isinstance(c["name"], str) else "?", "rule": rule})
                obs = {"error": {"code": "CONTROLLER_BLOCKED", "rule": rule, "message": msg, "retryable": False}}
                messages.append({"role": "tool", "name": c["name"] if isinstance(c["name"], str) else "?",
                                 "content": json.dumps(obs, ensure_ascii=False)})
                continue
            obs = env.execute_tool(c["name"], c["arguments"])
            st.add(c["name"], c["arguments"], obs)
            st.calls_used = env.n_calls
            messages.append({"role": "tool", "name": c["name"] if isinstance(c["name"], str) else "?",
                             "content": json.dumps(obs, ensure_ascii=False)})
            if env.terminated:
                break
        if env.terminated:
            break
        if last_turn and use_guard and any(b["turn"] == turn and (b["rule"] == "final_turn" or guard_version == "v2")
                                           for b in ctl["blocks"]):
            # budget rule: one extra generation to answer
            prompt = render(tok, messages, tools)
            g = generate(prompt, turn + 1, 0)
            parsed = parse_tool_calls(g.text)
            ctl["extra_generations"] += 1
            turns.append({"turn": turn + 1, "completion": g.text, "finish_reason": g.finish_reason, "n_prompt_tokens": g.n_prompt_tokens,
                          "n_output_tokens": g.n_output_tokens, "latency_s": round(g.latency_s, 4), "n_blocks": parsed.n_blocks,
                          "parse_errors": parsed.errors, "parse_flags": parsed.flags, "n_calls": 0, "controller": "final_turn_answer"})
            if parsed.n_blocks == 0:
                env.terminate(g.text.strip(), "final_answer")
            break
    if not env.terminated:
        env.terminate(None, "max_turns")
    val = env.validate_task()
    trace = env.get_execution_trace()
    ctl["judge_latency_s"] = round(ctl["judge_latency_s"], 4)
    return {"task_id": task_id, "sample": 0, "seed": seed, "prompt_format": prompt_format, "turns": turns, "messages": messages,
            "final_answer": env.final_answer, "termination_reason": env.termination_reason, "validation": val, "trace": trace,
            "summary": env.summary(), "controller": ctl, "episode_wall_s": round(time.perf_counter() - t_ep, 4),
            "tool_wall_ms": round(sum(s["wall_ms"] for s in trace), 3),
            "n_prompt_tokens": sum(t["n_prompt_tokens"] for t in turns), "n_output_tokens": sum(t["n_output_tokens"] for t in turns),
            "inference_latency_s": round(sum(t["latency_s"] for t in turns), 4)}
