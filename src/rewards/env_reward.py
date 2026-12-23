"""Reward interface for Phase 4 (not used for training in Phase 3).

`components(validation, trace)` returns the raw, independently preserved reward components of one
episode, computed only from the environment's validation result and execution trace. No weights
are defined here: `combine` refuses to run without an explicit, complete weight dict, so a
training run must state its weighting (and log it) rather than inherit a default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

RECOVERY_OUTCOMES = ("no_errors", "recovered", "not_recovered", "correctly_stopped", "not_handled", "handled")


@dataclass(frozen=True)
class RewardComponents:
    task_success: int                  # 1 iff every hard validator check passed
    constraint_satisfaction: float     # share of all checks passed (hard + soft)
    hard_constraint_satisfaction: float
    invalid_tool_calls: int            # unknown tool, schema/semantic argument errors, malformed blocks
    unnecessary_tool_calls: int        # calls outside the task's relevant tools, redundant repeats, any call on no-tool tasks
    redundant_tool_calls: int          # identical successful read-only calls with unchanged state
    n_tool_calls: int                  # attempted calls
    execution_cost: float              # simulated cost units
    execution_latency_ms: int          # simulated latency (timeouts charged in full)
    measured_tool_wall_ms: float       # real handler time (reported separately; not a reward signal by default)
    recovery_outcome: str              # see RECOVERY_OUTCOMES
    unintended_state_changes: int
    terminated_by_limit: int           # 1 if cut off by turns / tool calls / context instead of answering
    failed_hard_checks: tuple = ()     # names of the hard validator checks that failed (which constraint broke)

    def as_dict(self) -> dict:
        return asdict(self)


def components(validation: dict, trace: list[dict]) -> RewardComponents:
    hard = [c for c in validation["checks"] if c["hard"]]
    return RewardComponents(
        task_success=int(validation["success"]),
        constraint_satisfaction=validation["constraint_satisfaction"],
        hard_constraint_satisfaction=round(sum(c["passed"] for c in hard) / len(hard), 4) if hard else 1.0,
        invalid_tool_calls=validation["n_invalid_calls"],
        unnecessary_tool_calls=validation["n_unnecessary_calls"],
        redundant_tool_calls=validation["n_redundant_calls"],
        n_tool_calls=validation["n_attempted_calls"],
        execution_cost=validation["sim_cost"],
        execution_latency_ms=validation["sim_latency_ms"],
        measured_tool_wall_ms=round(sum(s.get("wall_ms", 0.0) for s in trace), 3),
        recovery_outcome=validation["recovery"]["outcome"],
        unintended_state_changes=len(validation["unintended_changes"]),
        terminated_by_limit=int(validation["termination_reason"] != "final_answer"),
        failed_hard_checks=tuple(sorted({c["name"] for c in hard if not c["passed"]})),
    )


NUMERIC = ("task_success", "constraint_satisfaction", "hard_constraint_satisfaction", "invalid_tool_calls",
           "unnecessary_tool_calls", "redundant_tool_calls", "n_tool_calls", "execution_cost", "execution_latency_ms",
           "unintended_state_changes", "terminated_by_limit")


def combine(c: RewardComponents, weights: dict, recovery_bonus: dict | None = None) -> float:
    """Weighted sum for experiments. Every numeric component must be given a weight (0 allowed);
    recovery outcomes map to a bonus only through an explicit dict. Not finalized in Phase 3."""
    missing = [k for k in NUMERIC if k not in weights]
    if missing:
        raise ValueError(f"reward weights must be explicit; missing: {missing}")
    extra = set(weights) - set(NUMERIC)
    if extra:
        raise ValueError(f"unknown reward components: {sorted(extra)}")
    r = sum(weights[k] * float(getattr(c, k)) for k in NUMERIC)
    if recovery_bonus:
        r += recovery_bonus.get(c.recovery_outcome, 0.0)
    return r
