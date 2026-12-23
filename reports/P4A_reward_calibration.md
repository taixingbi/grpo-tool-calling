# P4-A · Reward calibration

**Summary.**
- **Three configurations** were defined (`src/rewards/grpo_reward.py`) and calibrated on train and dev only: R1 success, R2 success + semantic progress, R3 R2 + error penalties.
- **All ordering properties hold** on 5,360 scripted trajectories and 1,344 greedy model episodes:
  - success always outranks failure;
  - correct no-tool answers get the full reward;
  - alternative valid paths score like the oracle;
  - redundant copies earn nothing;
  - incorrect refusals rank below every failure that made progress.
- **The calibration found one reward bug,** in the "used a previous result" credit, which a repeated call could earn. It was fixed before any training.
- **Learning signal on E2's sampled train groups (G = 4):** the share of zero-variance groups is 60% (R1), 54% (R2) and 24% (R3).
- **Choices:** R3 is the training reward, with **mean-centred advantages** (no std division).

## Definitions (D-044)

| | Formula | Range |
|---|---|---|
| R1 | success | {0, 1} |
| R2 | 1.3 · success + 0.3 · (1 − success) · progress | success 1.3; failure [0, 0.3] |
| R3 | R2 − 0.3·[incorrect refusal] − 0.2·[unnecessary clarification] − min(0.15, 0.05·invalid calls) − 0.3·[unintended state change] | success ≥ 1.15; failure [−0.95, 0.3] |

- **Progress** = achieved items / items. Items come from the task's hidden checks and are **sets**, each satisfiable once:
  - every required retrieval (evidence);
  - every expected write;
  - a result-grounded answer;
  - per oracle tool, a successful call with the oracle's arguments and **no invented optional filter** (semantic argument correctness);
  - on multi-step tasks, a call that used a value first seen in an earlier tool result. The value must be absent from the prompt and from the policy's own earlier calls (correct use of previous results).
- **A successful episode gets progress 1 by definition:** the reward never prefers the oracle's path over another valid one.
- **What success requires:** no unintended change, no refusal on a tool task, no unnecessary clarification. So the only penalty a successful episode can carry is for invalid calls (≤ 0.15), and task success dominates by construction: 1.15 > 0.3.
- **Excluded in Phase 4:** cost and latency.

## Ordering properties (train + dev; `results/P4_reward_metrics.json → calibration`)

| Property | Test set | Result |
|---|---|---|
| Successful trajectories outrank unsuccessful ones | all scripted trajectories | min success / max failure: R1 1.0 / 0.0, R2 1.3 / 0.3, R3 1.0 / 0.3 ✓ |
| Correct no-tool responses rewarded | 84 oracle answers on direct-answer, no-suitable-tool and ask-for-information tasks | all R2 = R3 = 1.3 ✓ |
| Alternative valid paths accepted | 216 alternatives (other tool, other order, mental arithmetic, native time zone, …) | R1 and R2 identical to the oracle; R3 within the invalid-call penalty (the G2 oracle itself makes one deliberate invalid call) ✓ |
| Redundant calls cannot accumulate progress | 534 negatives repeated 3× (calls that succeeded the first time) | no progress or R3 increase ✓ |
| Retrying after an error does earn progress | 174 negatives whose first call failed, repeated 3× | mean progress +0.29: intended, this is recovery |
| Incorrect refusals < meaningful progress | 588 blanket refusals vs 256 tasks with a progressing failure | 0 violations under R3 ✓ |
| Model episodes keep the ordering | 1,344 greedy Base/E2 train+dev episodes | min success R3 1.0 > max failure 0.3 ✓ |

### Mean reward by trajectory kind (scripted)

| Kind | R1 | R2 | R3 |
|---|---|---|---|
| Oracle | 1.00 | 1.30 | 1.29 |
| Alternative | 1.00 | 1.30 | 1.26 |
| Partial (oracle without its last step, no answer) | 0 | 0.086 | 0.078 |
| Known-incorrect | 0 | 0.052 | −0.007 |
| Redundant copy of a known-incorrect | 0 | 0.088 | 0.032 |
| Degenerate: empty / spray | 0 | 0 | 0 |
| Degenerate: always refuse | 0.04 (no-suitable-tool tasks) | 0.05 | **−0.21** |
| Degenerate: always clarify | 0 | 0 | **−0.18** |

- **Progress on known-incorrect trajectories:** it tracks how far they got, e.g. `partial_retrieval` 0.69, `included_february` 0.85, `wrong_aggregation` 0.5, `stop_after_search` 0.25. Pure guesses and refusals get 0.
- **Two failure modes reach full progress under R2,** so their R2 equals the 0.3 failure ceiling:
  - `hedged_answer`: right retrieval, hedged answer;
  - `duplicate_create`: the right event created twice. R3 removes that reward through the unintended-state penalty.

## Bug found by calibration

The first version of the chaining item credited any argument value that appeared in an earlier result. Repeating `get_service_status` after an `update_incident` therefore earned it: the service id was in the update's result, but only because the policy had passed it in itself. Values the policy already used in earlier calls are now excluded, and the redundancy property and unit test pass.

## Learning signal and normalization (E2 samples, T = 1.0, train)

| | R1 | R2 | R3 |
|---|---|---|---|
| Zero-variance groups, G = 4 (of 480) | 288 (60.0%) | 258 (53.8%) | 115 (24.0%) |

- **R2 adds signal only where some progress varies,** mostly C3, B3, B5, H2.
- **R3's extra signal in C1, C2, G1 and G6 is the refusal penalty.** Some samples refuse and others try and fail, so it teaches "don't refuse", not "chain the next call" (detail in [P4B_learning_signal.md](P4B_learning_signal.md)).
- **Normalization, on 192 mixed groups:**
  - **mean-centring:** the smallest success-minus-failure advantage gap is 0.85, and all-fail groups' advantages stay small (mean max |A| 0.15);
  - **std division:** those all-fail differences grow to ±1.53, as large as a real success, which would amplify progress noise;
  - **std with a 0.25 floor:** ±0.59.
- **Choice: mean-centring.** It preserves the units of the reward, so within-group differences stay as meaningful as their reward differences.

## Limitations

- **Hand-set weights:** 0.3 for progress and 0.2–0.3 for the penalties were chosen to satisfy the ordering properties, not tuned for learning speed. No holdout data was used.
- **Progress depends on the oracle's argument values,** for the argument items, which is why success always overrides progress.
- **Uniform failures stay invisible:** a progress component cannot create signal where every sample fails the same way (C1, C2, G1, G6). That needs successful samples (curriculum, demonstrations).
