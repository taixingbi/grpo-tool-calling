# Phase 4-G — Root-cause analysis of invocation and termination failures (CPU)

- **Source:** the P4-F final-window rollouts. These are 7 frozen models × 2 prompt formats × 402 confirm tasks, all from one window.
- **Script:** `scripts/p4g_root_cause.py`, output `results/P4G_root_cause.json`, aggregates only.
- **Oracle use:** the hidden task spec (oracle and alternative trajectories, checks, failure plan) serves only as an offline labeler. It is never a controller input, except for the C4 diagnostic.

## 1. Failure taxonomy (failed episodes, env format; first matching rule)

| Class | base | E2 | d020 | s20w | T3s43 |
|---|---:|---:|---:|---:|---:|
| unnecessary initial invocation | 0 | 1 | 0 | 0 | 0 |
| incorrect refusal | 15 | **101** | 42 | 0 | 0 |
| missing required information (should have asked) | 8 | 4 | 4 | 8 | 8 |
| incorrect tool selection | 20 | 16 | 17 | 13 | 25 |
| incorrect semantic arguments | 19 | 30 | 35 | 32 | **49** |
| repeated calls after success (episode hit a limit) | 0 | 0 | 0 | **27** | 4 |
| premature termination | **109** | 44 | 45 | 43 | 49 |
| failure to continue to an unseen tool | 54 | 32 | 50 | 12 | 23 |
| incorrect final answer (all evidence obtained) | 20 | 37 | 41 | 32 | 32 |
| transient-failure recovery | 12 | 13 | 15 | 0 | 0 |
| permanent-failure handling | 0 | 0 | 0 | 8 | 3 |
| other | 0 | 0 | 0 | 3 | 2 |
| **failed / 402** | 257 | 278 | 249 | 178 | 195 |

In the plain (BFCL-like) format, s20w's dominant failure is repeated calls after success: 44 failed episodes, and gs030 has 67.

The trade-off across training stages shows in which class dominates:
- base: premature termination;
- E2 and d020: incorrect refusal;
- s20w: repeat loops;
- T3s43: semantic-argument errors and premature termination.

## 2. Can the model tell "call succeeded", "information sufficient" and "task complete" apart?

The labels and actions are defined as follows:
- **State labels** are derived from the oracle at every decision point, matching reference-trajectory steps one-to-one:
  - INSUFFICIENT: information is still missing;
  - SUFFICIENT_PENDING: the information is in hand but a requested action is still pending;
  - COMPLETE.
- **The policy's action** at that point is one of:
  - ANSWER;
  - CALL_NEW;
  - CALL_REPEAT_OK: identical to an earlier successful call;
  - RETRY_SAME: identical to the call that just failed.

Action distributions after a **successful** last call, env format:

| State after an ok result | s20w ANSWER | s20w CALL_NEW | s20w CALL_REPEAT_OK | T3s43 ANSWER | T3s43 CALL_NEW | T3s43 CALL_REPEAT_OK |
|---|---:|---:|---:|---:|---:|---:|
| COMPLETE (n = 253 / 261) | **0.95** | 0.04 | 0.01 | **0.89** | 0.09 | 0.02 |
| INSUFFICIENT (n = 264 / 164) | 0.25 | 0.27 | **0.48** | **0.45** | 0.55 | 0.00 |

The same table in the plain format:

| State after an ok result | s20w ANSWER | s20w CALL_NEW | s20w CALL_REPEAT_OK | T3s43 ANSWER | T3s43 CALL_NEW | T3s43 CALL_REPEAT_OK |
|---|---:|---:|---:|---:|---:|---:|
| COMPLETE (n = 296 / 238) | 0.74 | 0.17 | 0.09 | 0.97 | 0.03 | 0.00 |
| INSUFFICIENT (n = 319 / 255) | 0.20 | 0.29 | **0.50** | 0.31 | 0.45 | 0.24 |

Reading:
- **Both models mostly stop once the task is complete.** "Successful call" and "complete" are not simply conflated.
- **When information is still insufficient after a successful call, they fail in opposite directions.**
  - s20w doesn't make the next new call. In half of those states it repeats the identical successful call, which returns the identical result. This is the repeat loop.
  - T3s43 never repeats, but it answers in 45% of those states, which is premature termination.
  - P4-F's corrective SFT therefore turned "repeat" into "stop", not into "make the next necessary call". The rate of correct continuation (CALL_NEW) went only from 27% to 55%.
- **After an error in an insufficient state, s20w repeats the identical failing call 67% of the time** (RETRY_SAME). That's appropriate for transient errors and wasteful for permanent ones.

## 3. The timezone (X2) case: an erratum to P4-F

In P4-F, the X2 regression was described as T3s43 "skipping the timezone-conversion tool". The traces show something different:

| X2_timezone_event (30 tasks, env) | success | calls `convert_timezone` first | `create_calendar_event` with `timezone=` argument |
|---|---:|---:|---:|
| base | 11 | 0 | 26 |
| E2 | 10 | 0 | 12 |
| d020 | 14 | 0 | 30 |
| s20w | **29** | 0 | 29 |
| gs030 | 30 | 0 | 30 |
| T3 | 7 | 0 | 7 |
| **T3s43** | **7** | 0 | 7 |

- **No model ever calls `convert_timezone`.** s20w succeeds by the alternative path the task allows: a single `create_calendar_event` with its native `timezone` argument.
- **T3s43 still makes that single call but drops the `timezone` argument** in 23 of 30 tasks. That creates the event at the right clock time in the user's own zone.
- So the P4-F unseen-tool loss on X2 is an **omitted semantic argument**, not a failure to continue to an unseen tool and not premature termination. The plausible cause is P4-F's corrective data (categories B5/F3), which discouraged filling optional arguments that the user did not state. An optional argument is now under-filled even when the user did state it ("in Sydney time").
- An invocation controller (when to call, when to stop) can't fix this class of error, because the call is made and the episode terminates correctly.

D-061 records the correction. The P4-F reports are not rewritten.

## 4. Harness

The harness is ruled out again for the repeats:
- every repeated call in these traces is an identical model-emitted call that the environment executed and answered with an identical result;
- the observation is in the prompt at the next turn (verified in P4-F, with 0 template mismatches);
- nothing in the harness re-issues calls.

The new controlled harness with controller C0 reproduces `run_episode` message for message on every scripted episode tested (`tests/test_p4g.py`, plus the CPU checks in `P4G_controller_design.md`).

## 5. What this implies for a controller

| Failure class | Observable at decision time? | Controller that can act |
|---|---|---|
| repeated identical successful call | yes: the identical call already has a result in the history | C1 guard (deterministic) |
| identical repeat after a non-retryable error | yes: `retryable: false` in the observation | C1 guard |
| unknown tool, missing required argument | yes: tool schema | C1 guard (the environment also rejects these) |
| premature termination | only semantically: does the history answer the request? | C2/C3 judge |
| unnecessary first call, missing user information | only semantically | C2/C3 judge |
| wrong or omitted semantic arguments (X2) | no: the call is well-formed | none of the controllers |
| incorrect final answer with correct evidence | no | none |

On s20w's env traces, the classes a controller could address account for:
- 27 repeat + 8 permanent + 43 premature + 8 missing-information = 86 of 178 failures (48%);
- of these, the 35 repeat and permanent-failure failures are deterministically detectable.

The other 52% of failures (semantic arguments, final answers, tool selection) can't be reached by any invocation controller.
