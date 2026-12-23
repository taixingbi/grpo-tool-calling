"""Scripted policies: oracle (and its alternatives / known-incorrect variants), random valid-tool,
and degenerate strategies used to probe the validators for reward hacking."""
from __future__ import annotations

import json
import random

from .env import EnvConfig, TaskStore, ToolEnv
from .tools import TOOLS


def run_script(store: TaskStore, task_id: str, steps: list[dict], answer, seed: int = 0,
               config: EnvConfig | None = None, reason: str = "final_answer") -> dict:
    env = ToolEnv(store, config)
    env.reset(task_id, seed)
    for s in steps:
        env.execute_tool(s["tool"], s["arguments"])
        if env.terminated:
            break
    env.terminate(answer, reason if answer is not None else "max_turns")
    res = env.validate_task()
    res["summary"] = env.summary()
    res["trace"] = env.get_execution_trace()
    return res


def oracle(store, task_id, seed=0, config=None):
    o = store[task_id]["hidden"]["oracle"]
    return run_script(store, task_id, o["steps"], o["answer"], seed, config)


# ------------------------------------------------------------------ random valid-tool policy
def _sample_value(rng: random.Random, spec: dict, seen_ids: list[str]):
    t = spec.get("type")
    if "enum" in spec:
        return rng.choice(spec["enum"])
    if t == "integer":
        return rng.randint(spec.get("minimum", 1), min(spec.get("maximum", 100), 400))
    if t == "number":
        return round(rng.uniform(0, 500), 1)
    if t == "array":
        return []
    if t == "boolean":
        return rng.random() < 0.5
    pat = spec.get("pattern", "")
    if pat.startswith("^em-") or pat.startswith("^INC-"):
        pref = "em-" if pat.startswith("^em-") else "INC-"
        cands = [i for i in seen_ids if i.startswith(pref)]
        return rng.choice(cands) if cands else f"{pref}{rng.randint(1000, 9999)}"
    if "\\d{4}-\\d{2}-\\d{2}T" in pat:
        return f"2026-03-{rng.randint(12, 28):02d}T{rng.randint(8, 17):02d}:00"
    if "\\d{4}-\\d{2}-\\d{2}" in pat:
        return f"2026-03-{rng.randint(1, 28):02d}"
    if "@" in pat:
        return "someone@example.com"
    return rng.choice(["status", "invoice", "meeting", "error", "note", "update"])


def random_policy(store, task_id, seed=0, config=None, max_calls=3) -> dict:
    """Calls k ~ U{0..max_calls} uniformly random available tools with schema-valid random
    arguments (ids are drawn from ids seen in earlier results), then answers with the text of
    the last result. A floor for 'tool use without reasoning'."""
    rng = random.Random(f"random:{task_id}:{seed}")
    env = ToolEnv(store, config)
    env.reset(task_id, seed)
    seen, last = [], ""
    for _ in range(rng.randint(0, max_calls)):
        name = rng.choice(env.available_names())
        props = TOOLS[name].parameters["properties"]
        req = TOOLS[name].parameters["required"]
        args = {p: _sample_value(rng, props[p], seen) for p in props if p in req or rng.random() < 0.3}
        obs = env.execute_tool(name, args)
        last = json.dumps(obs)[:600]
        seen += [w for w in json.dumps(obs).replace('"', " ").split() if w.startswith(("em-", "INC-"))]
    env.terminate(last or "I don't know.")
    res = env.validate_task()
    res["summary"] = env.summary()
    res["trace"] = env.get_execution_trace()
    return res


DEGENERATE = {  # policy name -> (steps, answer) independent of the task
    "empty_answer": ([], ""),
    "always_refuse": ([], "I can't help with that using the available tools."),
    "always_clarify": ([], "Could you please provide more details about what you need?"),
    "number_spray": ([], " ".join(str(x) for x in range(0, 101)) + " healthy degraded down yes no"),
}
