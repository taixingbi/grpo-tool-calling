# P4-B · Learning-signal analysis

**Summary.**
- **Setup:** Base and E2 were sampled on the 480 train tasks at T = 1.0 with groups of G = 4 and G = 8 (window 1, 343 s of shared-service downtime). Every episode was scored with R1, R2 and R3.
- **Signal elsewhere:** larger groups and the R3 penalties produce a usable signal on most of the train distribution (zero-variance groups: 14% with G = 8 and R3).
- **No signal where it matters most:** C1 (search → get), C2 (retrieve → calculate), G1 (transient retry) and G6 (timeout retry) produced **0 successes in 1,280 episodes** per model.
  - **What the models do there:** they barely call the first tool (C1: 0.08 calls for Base, 0 for E2), or make one call and give up (G1/G6).
  - **What R3 sees there:** the only variance is refuse vs not-refuse. R2 progress never varies in C1, C2 or G1.
- **Remedy, as the brief prescribes:**
  - a **curriculum** for GRPO;
  - **218 execution-verified demonstrations** from train templates for a separate Execution-SFT intervention (arm E, and arm F = E + GRPO).

## Overall (train split, T = 1.0)

| | Base G = 4 | Base G = 8 | E2 G = 4 | E2 G = 8 |
|---|---|---|---|---|
| Success rate per sample | 40.5% | 40.0% | 36.3% | 36.4% |
| Groups with ≥ 1 success (of 480) | 285 | 317 | 272 | 313 |
| Zero-variance groups, R1 | 60.6% | 46.0% | 61.0% | 45.4% |
| Zero-variance groups, R2 | 53.5% | 39.0% | 54.6% | 38.8% |
| Zero-variance groups, R3 | 26.0% | **14.0%** | 25.0% | **11.5%** |
| Partial progress among failures | 22.4% | 21.7% | 18.6% | 18.0% |
| Incorrect refusal rate (per sample) | 4.6% | 4.7% | 20.0% | 20.2% |
| Multi-step completion | 5.0% | 5.0% | 6.7% | 6.3% |

- **G = 8 is the group size used for GRPO.** It removes about half of the zero-variance groups compared with G = 4 at the same cost per task. G = 16 was not needed for the rest of the distribution, and it cannot help C1, C2, G1 and G6 (below).
- **E2 refuses about four times as often as Base when sampled,** consistent with Phase 3's greedy result.

## The four target families (G = 8, 160 episodes each per model)

| Family | Model | Successes | Groups with a success | Mean tool calls | Refusals | Retries after error | Chained a result | Groups with R2 / R3 variance (of 20) |
|---|---|---|---|---|---|---|---|---|
| C1 search → get | Base | 0 | 0 | 0.08 | 42 | 0 | 0 | 0 / 20 |
| | E2 | 0 | 0 | 0.00 | 120 | 0 | 0 | 0 / 19 |
| C2 retrieve → calculate | Base | 0 | 0 | 0.44 | 29 | 4 | 0 | 0 / 19 |
| | E2 | 0 | 0 | 0.02 | 118 | 0 | 0 | 0 / 17 |
| G1 transient → retry | Base | 0 | 0 | 1.00 | 14 | 0 | 0 | 0 / 14 |
| | E2 | 0 | 0 | 0.99 | 45 | 0 | 0 | 0 / 19 |
| G6 timeout → retry | Base | 0 | 0 | 1.06 | 8 | 5 | 0 | 4 / 20 |
| | E2 | 0 | 0 | 1.02 | 65 | 1 | 0 | 0 / 20 |

- **What R3 "signal" means in these families:** episodes that refuse score −0.3, episodes that try and fail score 0 to 0.3. GRPO can therefore learn *not to refuse* here. It cannot learn *to open the email, chain the next call, or retry*, because no sample ever does it.
- **More sampling would not fix this:** from G = 4 to G = 8, the count of successes stays at exactly 0.

## Interventions

1. **Curriculum** (`STAGES` in `src/training/grpo_train.py`). Over 40 steps:
   - **stages:** single-step tool use → semantic arguments and clarification decisions → two dependent calls, invalid-argument and missing-record recovery → transient-failure recovery → longer chains (C2);
   - **replay:** half of each step's tasks come from the current stage and half from all stages so far.
2. **Training pools:** both are built from **train templates only** (t0/t1 of the 24 core families), with fresh seeds and their own split labels. Dev or holdout templates: 0; prompts shared with dev or holdout: 0 (`data/manifests/derived/p4_pools.json`).
   - **GRPO pool:** 960 tasks.
   - **Demo pool:** 218 tasks.
3. **Execution-verified demonstrations** (`scripts/p4_build_demos.py`): the oracle trajectory of each demo-pool task, executed in a fresh environment and rendered exactly like a rollout (system prompt, user prompt, raw `<tool_call>` assistant turns, real observations, final answer).
   - **Kept only if the environment validates it:** 218 of 218.
   - **Split:** 200 train, 18 validation.
   - **Weighting:** about 19 each for C1, C2, G1 and G6, about 10 for C3, B3 and F3, about 6 for the other families. 97 are multi-turn.
   - **Masking:** assistant-only over every assistant turn.
   - **Excluded:** dev and holdout tasks, their validators and their oracle trajectories.
