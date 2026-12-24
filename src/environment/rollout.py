"""Multi-turn LLM rollouts against ToolEnv.

The policy sees exactly: SYSTEM_PROMPT, the task's user prompt, the 15 tool definitions (Qwen2.5
chat template, Hermes <tool_call> format), its own previous turns and the tool observations.
It never sees validators, expected values, oracle trajectories, failure plans or costs.

Per model turn: render -> generate -> parse <tool_call> blocks (src/evaluation/parser.py, lenient);
the raw completion is appended as the assistant message (what the model emitted, verbatim)
  * no blocks            -> final answer, episode ends
  * blocks               -> each parsed call is executed; each unparseable block is recorded as
                            MALFORMED_TOOL_CALL; observations go back as `tool` messages
Limits: EnvConfig.max_turns model turns, max_tool_calls attempted calls, max_prompt_tokens.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Callable

from src.evaluation.parser import parse_tool_calls

from .env import EnvConfig, TaskStore, ToolEnv, public_view

SYSTEM_PROMPT = (
    "You are a helpful assistant with tools for the user's email, calendar and notes, the company's "
    "services and incidents, and general utilities.\n"
    "Current date and time: Wednesday, March 11, 2026, 09:00 (America/New_York). The user is Alex Morgan "
    "(alex.morgan@example.com).\n"
    "Use a tool only when it is needed. If no available tool can do what the user asks, say so. If the "
    "request is missing information that you need, ask the user. When you are finished, reply to the user "
    "in plain text.")
SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
# P4-F "plain" prompt condition: no project system prompt (the Qwen2.5 template then inserts its default
# system prompt, as in BFCL), the date/user context moves into the user message.
PLAIN_CONTEXT = ("(Context: it is Wednesday, March 11, 2026, 09:00 America/New_York. "
                 "I am Alex Morgan, alex.morgan@example.com.)\n")
PROMPT_FORMATS = ("env", "plain")


def initial_messages(prompt: str, prompt_format: str = "env") -> list[dict]:
    if prompt_format == "env":
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    if prompt_format == "plain":
        return [{"role": "user", "content": PLAIN_CONTEXT + prompt}]
    raise ValueError(prompt_format)


@dataclass
class GenResult:
    text: str
    n_prompt_tokens: int
    n_output_tokens: int
    latency_s: float
    finish_reason: str


Generate = Callable[[str, int, int], GenResult]   # (prompt, turn, sample) -> GenResult


def render(tok, messages, tools) -> str:
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)


def run_episode(store: TaskStore, task_id: str, generate: Generate, tok, config: EnvConfig | None = None,
                seed: int = 0, sample: int = 0, prompt_format: str = "env") -> dict:
    cfg = config or EnvConfig()
    env = ToolEnv(store, cfg)
    pub = env.reset(task_id, seed)
    assert set(pub) == {"task_id", "prompt"}
    tools = env.get_available_tools()
    messages = initial_messages(pub["prompt"], prompt_format)
    turns = []
    t_ep = time.perf_counter()
    for turn in range(cfg.max_turns):
        prompt = render(tok, messages, tools)
        n_local = len(tok(prompt, add_special_tokens=False)["input_ids"])
        if n_local > cfg.max_prompt_tokens:
            env.terminate(None, "max_prompt_tokens")
            break
        g = generate(prompt, turn, sample)
        parsed = parse_tool_calls(g.text)
        rec = {"turn": turn, "completion": g.text, "finish_reason": g.finish_reason,
               "n_prompt_tokens": g.n_prompt_tokens, "n_output_tokens": g.n_output_tokens,
               "latency_s": round(g.latency_s, 4), "n_blocks": parsed.n_blocks, "parse_errors": parsed.errors,
               "parse_flags": parsed.flags, "n_calls": len(parsed.calls)}
        turns.append(rec)
        if parsed.n_blocks == 0:
            env.terminate(g.text.strip(), "final_answer")
            break
        # the model's own text (tool-call blocks included) is the assistant turn it is shown next time
        messages.append({"role": "assistant", "content": g.text})
        t_tools = time.perf_counter()
        for err in parsed.errors:
            obs = env.record_malformed(g.text, err)
            messages.append({"role": "tool", "content": json.dumps(obs)})
        for c in parsed.calls:
            obs = env.execute_tool(c["name"], c["arguments"])
            messages.append({"role": "tool", "name": c["name"] if isinstance(c["name"], str) else "?",
                             "content": json.dumps(obs, ensure_ascii=False)})
            if env.terminated:
                break
        rec["tool_exec_wall_s"] = round(time.perf_counter() - t_tools, 6)
        if env.terminated:
            break
    else:
        env.terminate(None, "max_turns")
    val = env.validate_task()
    trace = env.get_execution_trace()
    return {"task_id": task_id, "sample": sample, "seed": seed, "prompt_format": prompt_format, "turns": turns, "messages": messages,
            "final_answer": env.final_answer, "termination_reason": env.termination_reason,
            "validation": val, "trace": trace, "summary": env.summary(),
            "episode_wall_s": round(time.perf_counter() - t_ep, 4),
            "tool_wall_ms": round(sum(s["wall_ms"] for s in trace), 3),
            "n_prompt_tokens": sum(t["n_prompt_tokens"] for t in turns),
            "n_output_tokens": sum(t["n_output_tokens"] for t in turns),
            "inference_latency_s": round(sum(t["latency_s"] for t in turns), 4)}


def scripted_generator(store: TaskStore, steps_key: str = "oracle") -> Generate:
    """A fake LLM that replays a task's oracle as Hermes text, one call per turn (for tests)."""
    state: dict = {}

    def gen_for(task_id):
        o = store[task_id]["hidden"]["oracle"]

        def g(prompt, turn, sample):
            if turn < len(o["steps"]):
                s = o["steps"][turn]
                text = "<tool_call>\n" + json.dumps({"name": s["tool"], "arguments": s["arguments"]}) + "\n</tool_call>"
            else:
                text = o["answer"]
            return GenResult(text, len(prompt) // 4, len(text) // 4, 0.0, "stop")
        return g
    state["for"] = gen_for
    return state["for"]


def public_messages_ok(task: dict, messages: list[dict]) -> bool:
    """Leakage check: nothing from the hidden spec appears in what the policy was shown before its
    first action (system + user prompt)."""
    shown = json.dumps(messages[:2])
    h = task["hidden"]
    secrets = [json.dumps(h["checks"]), json.dumps(h["oracle"]), json.dumps(h["failure_plan"])]
    return public_view(task)["prompt"] == messages[1]["content"] and not any(s in shown for s in secrets if len(s) > 4)
