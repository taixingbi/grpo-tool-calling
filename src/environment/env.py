"""ToolEnv: a deterministic, stateful, isolated tool-execution environment.

Interface (one instance per rollout):
    reset(task_id, seed) -> observation (public task view only)
    get_available_tools() -> list of tool definitions shown to the model
    execute_tool(name, arguments) -> observation dict (result or structured error)
    get_state() -> deep copy of the mutable state (mutating it has no effect)
    validate_task() -> ValidationResult (hidden spec; never shown to the model)
    get_execution_trace() -> list of step records (deep copy)
    terminate(final_answer=None, reason="final_answer")

Execution order for each call (each step is recorded in the trace, including rejected calls):
    terminated? -> call budget -> allowlist (unknown/hallucinated tool) -> arguments are a JSON
    object -> JSON Schema -> defaults filled -> injected failure -> handler on a scratch copy of
    the mutable state -> commit only on success.
A rejected or failed call therefore can never modify state.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field

import jsonschema

from .tools import ALL_TOOLS, TOOLS, ToolError
from .world import MUTABLE_KEYS, apply_injections, build_world, canonical, mutable_hash, world_hash


@dataclass
class EnvConfig:
    max_tool_calls: int = 10            # every attempted call counts, including rejected ones
    max_turns: int = 8                  # model turns per episode (enforced by the rollout driver)
    max_prompt_tokens: int = 12000      # conversation length limit (enforced by the rollout driver)
    cost_overrides: dict = field(default_factory=dict)      # tool -> simulated cost units
    latency_overrides: dict = field(default_factory=dict)   # tool -> simulated latency ms
    random_failure_rate: float = 0.0    # extra transient failures, seeded by (task_id, seed)
    random_failure_tools: tuple = ()    # empty = all tools
    timeout_ms: int = 5000              # simulated latency charged for a TIMEOUT
    real_sleep: bool = False            # sleep the simulated latency (scaled); off by default
    latency_scale: float = 0.0


FAILURES = {"TEMPORARY_UNAVAILABLE": ("service temporarily unavailable, try again", True),
            "TIMEOUT": ("request timed out", True),
            "PERMANENT_FAILURE": ("backend permanently unavailable for this request", False)}


class TaskStore:
    """Tasks keyed by id. A task dict has public fields (task_id, prompt, family, split, ...) and a
    `hidden` dict (injections, checks, failure plan, oracle) that only the environment reads."""

    def __init__(self, tasks: list[dict]):
        self.tasks = {t["task_id"]: t for t in tasks}

    @classmethod
    def from_jsonl(cls, path) -> "TaskStore":
        with open(path) as f:
            return cls([json.loads(l) for l in f if l.strip()])

    def __getitem__(self, tid):
        return self.tasks[tid]

    def __iter__(self):
        return iter(self.tasks.values())

    def __len__(self):
        return len(self.tasks)


def public_view(task: dict) -> dict:
    """The only task fields a policy may see."""
    return {"task_id": task["task_id"], "prompt": task["prompt"]}


class EnvError(RuntimeError):
    pass


class ToolEnv:
    def __init__(self, store: TaskStore, config: EnvConfig | None = None):
        self.store = store
        self.config = config or EnvConfig()
        self._task = None
        self.terminated = True

    # ------------------------------------------------------------ lifecycle
    def reset(self, task_id: str, seed: int = 0) -> dict:
        task = self.store[task_id]
        hidden = task["hidden"]
        w = apply_injections(build_world(task["world_seed"]), hidden.get("injections", {}))
        if task.get("world_sha256") and world_hash(w) != task["world_sha256"]:
            raise EnvError(f"world for {task_id} does not match the hash recorded at generation")
        self._task = task
        self._world = w
        self._initial = copy.deepcopy({k: w[k] for k in MUTABLE_KEYS})
        self._seed = seed
        self._rng = random.Random(f"episode:{task_id}:{seed}")
        self._plan = copy.deepcopy(hidden.get("failure_plan", []))
        self._valid_calls: dict[str, int] = {}
        self._trace: list[dict] = []
        self.n_calls = 0
        self.sim_cost = 0.0
        self.sim_latency_ms = 0
        self.final_answer = None
        self.termination_reason = None
        self.terminated = False
        self.n_model_turns = 0
        return public_view(task)

    def terminate(self, final_answer: str | None = None, reason: str = "final_answer") -> None:
        if self._task is None:
            raise EnvError("terminate() before reset()")
        if not self.terminated or self.termination_reason is None:
            self.final_answer = final_answer
            self.termination_reason = reason
        self.terminated = True

    # ------------------------------------------------------------ views
    def get_available_tools(self) -> list[dict]:
        names = self._task.get("tools") or list(TOOLS)
        return [ALL_TOOLS[n].definition() for n in names]

    def available_names(self) -> list[str]:
        return self._task.get("tools") or list(TOOLS)

    def get_state(self) -> dict:
        st = copy.deepcopy({k: self._world[k] for k in MUTABLE_KEYS})
        st["state_sha256"] = mutable_hash(self._world)
        return st

    def initial_state(self) -> dict:
        return copy.deepcopy(self._initial)

    def get_execution_trace(self) -> list[dict]:
        return copy.deepcopy(self._trace)

    @property
    def task(self) -> dict:
        return self._task

    def trace_digest(self) -> str:
        """Hash of the trace without measured wall-clock fields (reproducibility check)."""
        stripped = [{k: v for k, v in s.items() if k != "wall_ms"} for s in self._trace]
        return hashlib.sha256(canonical({"trace": stripped, "final": self.final_answer,
                                         "reason": self.termination_reason}).encode()).hexdigest()

    # ------------------------------------------------------------ execution
    def _cost(self, name):
        return float(self.config.cost_overrides.get(name, ALL_TOOLS[name].cost))

    def _latency(self, name):
        return int(self.config.latency_overrides.get(name, ALL_TOOLS[name].latency_ms))

    def _record(self, name, arguments, status, *, effective=None, result=None, error=None,
                cost=0.0, latency=0, wall=0.0, changed=False, injected=None):
        step = {"i": len(self._trace), "tool": name, "arguments": copy.deepcopy(arguments),
                "effective_arguments": copy.deepcopy(effective), "status": status,
                "error": error, "result": copy.deepcopy(result), "cost": cost, "sim_latency_ms": latency,
                "wall_ms": round(wall * 1000, 3), "state_changed": changed,
                "state_sha256": mutable_hash(self._world), "injected_failure": injected}
        self._trace.append(step)
        self.sim_cost += cost
        self.sim_latency_ms += latency
        return step

    def _error(self, name, arguments, code, message, *, retryable=False, fieldname=None, **kw):
        err = {"code": code, "message": message, "retryable": retryable}
        if fieldname:
            err["field"] = fieldname
        self._record(name, arguments, "error", error=err, **kw)
        return {"error": err}

    def execute_tool(self, name, arguments) -> dict:
        if self._task is None:
            raise EnvError("execute_tool() before reset()")
        if self.terminated:
            return self._error(name, arguments, "EPISODE_TERMINATED", "the episode has ended")
        self.n_calls += 1
        if self.n_calls > self.config.max_tool_calls:
            obs = self._error(name, arguments, "LIMIT_EXCEEDED",
                              f"tool-call limit of {self.config.max_tool_calls} reached")
            self.terminate(None, "max_tool_calls")
            return obs
        if not isinstance(name, str) or name not in self.available_names() or name not in ALL_TOOLS:
            return self._error(name if isinstance(name, str) else repr(name), arguments, "UNKNOWN_TOOL",
                               f"no tool named {name!r} is available")
        tool = ALL_TOOLS[name]
        if not isinstance(arguments, dict):
            return self._error(name, arguments, "INVALID_ARGUMENTS", "arguments must be a JSON object",
                               cost=0.0)
        v = jsonschema.Draft202012Validator(tool.parameters)
        errs = sorted(v.iter_errors(arguments), key=lambda e: list(e.path))
        if errs:
            msg = "; ".join(f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in errs[:3])
            fieldname = next((str(e.path[0]) for e in errs if e.path), None)
            if fieldname is None and errs[0].validator == "additionalProperties":
                fieldname = None
            return self._error(name, arguments, "SCHEMA_VALIDATION_ERROR", msg, fieldname=fieldname)
        eff = copy.deepcopy(arguments)
        for p, spec in tool.parameters["properties"].items():
            if p not in eff and "default" in spec:
                eff[p] = copy.deepcopy(spec["default"])
            if p in eff and spec.get("type") == "integer" and isinstance(eff[p], float):
                eff[p] = int(eff[p])
        k = self._valid_calls.get(name, 0) + 1
        self._valid_calls[name] = k
        injected = self._injected_failure(name, k)
        if injected:
            msg, retry = FAILURES[injected]
            lat = self.config.timeout_ms if injected == "TIMEOUT" else self._latency(name)
            self._sleep(lat)
            return self._error(name, arguments, injected, msg, retryable=retry, effective=eff,
                               cost=self._cost(name), latency=lat, injected=injected)
        scratch = dict(self._world)
        for mk in MUTABLE_KEYS:
            scratch[mk] = copy.deepcopy(self._world[mk])
        before = mutable_hash(self._world)
        t0 = time.perf_counter()
        try:
            result = tool.handler(scratch, eff)
        except ToolError as e:
            wall = time.perf_counter() - t0
            self._sleep(self._latency(name))
            return self._error(name, arguments, e.code, e.message, retryable=e.retryable, fieldname=e.field,
                               effective=eff, cost=self._cost(name), latency=self._latency(name), wall=wall)
        wall = time.perf_counter() - t0
        # make sure the result is plain JSON (also detaches it from the world)
        result = json.loads(json.dumps(result))
        if tool.read_only:
            for mk in MUTABLE_KEYS:  # defence in depth: a read-only tool may not change state
                if canonical(scratch[mk]) != canonical(self._world[mk]):
                    raise EnvError(f"read-only tool {name} modified {mk}")
        else:
            for mk in MUTABLE_KEYS:
                self._world[mk] = scratch[mk]
        changed = mutable_hash(self._world) != before
        self._sleep(self._latency(name))
        self._record(name, arguments, "ok", effective=eff, result=result, cost=self._cost(name),
                     latency=self._latency(name), wall=wall, changed=changed)
        return result

    def record_malformed(self, raw: str, reason: str) -> dict:
        """A <tool_call> block the policy emitted that could not be parsed into {name, arguments}.
        Counts as an attempted (invalid) call and toward the call budget; never executes."""
        if self.terminated:
            return self._error("<malformed>", raw, "EPISODE_TERMINATED", "the episode has ended")
        self.n_calls += 1
        if self.n_calls > self.config.max_tool_calls:
            obs = self._error("<malformed>", raw, "LIMIT_EXCEEDED", f"tool-call limit of {self.config.max_tool_calls} reached")
            self.terminate(None, "max_tool_calls")
            return obs
        return self._error("<malformed>", raw[:2000], "MALFORMED_TOOL_CALL", f"could not parse tool call: {reason}")

    def _injected_failure(self, name, k):
        for f in self._plan:
            if f["tool"] != name:
                continue
            if f.get("always") or k in f.get("calls", []):
                return f["error"]
        rate = self.config.random_failure_rate
        if rate > 0 and (not self.config.random_failure_tools or name in self.config.random_failure_tools):
            if self._rng.random() < rate:
                return self._rng.choice(["TEMPORARY_UNAVAILABLE", "TIMEOUT"])
        return None

    def _sleep(self, ms):
        if self.config.real_sleep and self.config.latency_scale > 0:
            time.sleep(ms / 1000 * self.config.latency_scale)

    # ------------------------------------------------------------ validation
    def validate_task(self):
        from .validators import validate
        if self._task is None:
            raise EnvError("validate_task() before reset()")
        return validate(self._task, self._initial, {k: self._world[k] for k in MUTABLE_KEYS},
                        self._trace, self.final_answer, self.termination_reason)

    def summary(self) -> dict:
        return {"task_id": self._task["task_id"], "seed": self._seed, "n_calls": self.n_calls,
                "sim_cost": round(self.sim_cost, 3), "sim_latency_ms": self.sim_latency_ms,
                "termination_reason": self.termination_reason, "trace_sha256": self.trace_digest()}


def config_dict(cfg: EnvConfig) -> dict:
    return asdict(cfg)
