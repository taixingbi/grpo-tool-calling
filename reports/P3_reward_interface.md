# P3 · Reward interface (prepared for Phase 4; not used for training)

**Summary.**
- **What it provides:** `src/rewards/env_reward.py` exposes 14 raw reward components per episode, computed only from the environment's validation record and execution trace.
- **No weights are finalized:** `combine()` refuses to run without an explicit, complete weight dict.
- **The components separate all eight reference behaviours,** the seven from the brief plus a failed recovery.
- **On real E2 samples:** successful and failed episodes differ clearly in every component.
- **But binary success gives no learning signal on 207 of 480 train tasks** (all four samples fail). Partial-credit components vary in only 55 of those 207 groups, and in **none** of the multi-step (C1, C2) or retry (G1, G6) families, where most of the headroom is.

## Components (preserved independently)

| Component | Type | Source |
|---|---|---|
| `task_success` | 0/1 | all hard validator checks pass |
| `constraint_satisfaction` | [0, 1] | share of all checks passed (hard + soft) |
| `hard_constraint_satisfaction` | [0, 1] | share of hard checks passed |
| `failed_hard_checks` | tuple of names | which constraints broke (e.g. `evidence`, `answer_number`, `event_created`, `no_unintended_changes`) |
| `invalid_tool_calls` | count | unknown tool, schema/semantic argument errors, malformed `<tool_call>` blocks |
| `unnecessary_tool_calls` | count | calls outside the task's relevant tools, redundant repeats; every call on a no-tool task |
| `redundant_tool_calls` | count | identical successful read-only calls with unchanged state |
| `n_tool_calls` | count | attempted calls |
| `execution_cost` | float | simulated cost (per-tool constants, configurable) |
| `execution_latency_ms` | int | simulated latency (a timeout is charged 5 s) |
| `measured_tool_wall_ms` | float | measured handler time; reported, not intended as a reward signal |
| `recovery_outcome` | enum | `no_errors`, `recovered`, `not_recovered`, `correctly_stopped`, `not_handled`, `handled` |
| `unintended_state_changes` | count | state differences no check expects |
| `terminated_by_limit` | 0/1 | cut off by turns, tool calls or context instead of answering |

- **`combine(c, weights, recovery_bonus=None)`** requires a weight for each of the 11 numeric components and rejects unknown names. The recovery outcome contributes only through an explicit bonus map.
- **Unit tests:** `tests/test_p3_pipeline.py::test_reward_components_and_explicit_weights`.

## Reference trajectories

`scripts/p3_reward_examples.py` builds each behaviour on every train instance of a suitable family (20 each) and records the components (`results/P3_reward_examples.json`).

| Behaviour (family) | success | hard CS | CS | invalid | unnecessary | redundant | cost | sim. latency ms | limit | recovery | failed hard checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Correct completion (C2) | 1 | 1.00 | 1.00 | 0 | 0 | 0 | 3.65 | 329 | 0 | no_errors | — |
| Incorrect arguments (B4, wrong aggregation) | 0 | 0.67 | 0.67 | 0 | 0 | 0 | 5.00 | 900 | 0 | no_errors | answer_number, answer_not_number |
| Incorrect tool selection (D1, notes vs KB) | 0 | 0.50 | 0.50 | 0 | **1** | 0 | 1.50 | 195 | 0 | no_errors | answer_*, **evidence** |
| Partial completion (C2, one invoice not opened) | 0 | 0.83 | 0.83 | 0 | 0 | 0 | 2.55 | 244 | 0 | no_errors | **evidence** only |
| Redundant calls (H2) | 1 | 1.00 | **0.80** | 0 | 0.5 | **0.5** | 3.50 | 370 | 0 | no_errors | — (soft `no_redundant` / `cost_budget` failed) |
| Premature termination (C2, cut off after one call) | 0 | 0.50 | 0.50 | 0 | 0 | 0 | 1.00 | 120 | **1** | no_errors | terminated_normally, … |
| Successful failure recovery (G1) | 1 | 1.00 | 1.00 | 0 | 0 | 0 | 2.00 | 180 | 0 | **recovered** | — |
| Failed recovery (G1, gives up) | 0 | 0.63 | 0.63 | 0 | 0 | 0 | 1.00 | 90 | 0 | **not_recovered** | answer_text, evidence |

Averages over 20 instances. For redundant calls the mean is 0.5 because half of the H2 trajectories are day-by-day searches: inefficient, not identical.

- **Separability:** every pair of behaviours differs in the signature (success, soft constraint missed, unnecessary calls, limit termination, recovery outcome, failed hard checks).
- **Scalar components are not enough on their own:** they don't separate incorrect arguments from partial completion (both succeed 0 times and have no extra calls). The `failed_hard_checks` component does (answer-value checks vs an all-of evidence check), which is why it is kept as a raw component.

## Signal on real model episodes (E2, train split, T = 1.0, n = 4; `results/P3_reward_signal_sampling.json`)

| Mean component | Successful episodes (694) | Failed episodes (1,226) |
|---|---|---|
| constraint satisfaction | 0.999 | 0.700 |
| tool calls | 0.88 | 0.60 |
| invalid calls | 0.03 | 0.16 |
| unnecessary calls | 0.03 | 0.09 |
| simulated cost | 1.52 | 0.91 |
| recovery outcomes | recovered 20, correctly stopped 67, handled 38 | not recovered 339, not handled 15 |

- **Groups with signal:** 192 of 480 train tasks (40%) have mixed success across the 4 samples, so binary success gives group-relative advantage there.
- **All-fail groups (207):**
  - partial credit (`hard_constraint_satisfaction`, `failed_hard_checks`) still varies in 55;
  - invalid-call counts vary in 68;
  - cost varies in 77.
- **No component varies in C1 (search → get), C2 (retrieve → calculate), G1 or G6 (retry):** every sample fails the same way, by stopping after the first call or giving up on the error.
- **Implication:** these skills need samples that succeed at least occasionally (curriculum, more samples per group, higher temperature, or demonstrations of the format) before any weighting of these components can help.

## Open decisions for Phase 4 (not taken here)

- **Weights** (success vs partial credit vs penalties for invalid, unnecessary and costly calls) and whether cost or latency enter the reward at all. They are not fixed here; they need a calibration study on train/dev only.
- **The recovery bonus:** whether `recovered` earns more than a clean success, which would create an incentive to provoke errors. The environment only injects failures on a fixed plan or at a seeded rate, so a policy cannot cause them, but such a bonus still distorts.
- **Turn-level vs episode-level credit for multi-step tasks.** The trace records per-call status, so turn-level shaping is possible.
- **Reward-hacking surface:** the probes (D-035, gate G12) cover premature termination, spraying, blanket refusal and clarification, text-only claims and redundant calls. A new weighting should rerun `scripts/p3_validate_env.py` and the reference trajectories before training.
