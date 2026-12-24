# Phase 4-G — Live evaluation (one bounded window, no training)

- **Results:** `results/P4G_comparison.json`, from `scripts/p4g_compare.py`, whose analysis was written and committed before the window together with the D-061 gates.
- **Runs:** the per-episode outputs stay under `results/p4g_runs/w1/` (gitignored).

## Window

| | |
|---|---|
| Host | gpu-node-1 only (gpu-node-2 not contacted) |
| Plan | `scripts/gpu/plans/p4g_w1.plan`: 2 job lines, checksum and required files verified on the node before anything was stopped |
| Serving | s20w (policy, 0.45 GPU memory) and the frozen judge, base Qwen2.5-1.5B-Instruct pinned revision (0.40), on one RTX 3090 at the same time, peak 22.5 GB; then T3s43 alone |
| Workstation jobs | 33/33 rc = 0 |
| Shared vLLM downtime | **2,143 s** (16:02:00 → 16:37:43 UTC); restore verified: health 200 in 25 s, `/v1/models` serves the 7B, test inference answered, 20.2 GB back on the card |
| Tuning | none: dev and confirm ran in the same window with the configuration frozen in D-061 |

All conditions used identical tasks and execution budgets (10 tool calls, 8 model turns), with greedy decoding for both the policy and the judge.

## P4-G confirm (288 tasks, env format): the gated comparison

| | s20w C0 | C1 guard | C2 judge | C3 hybrid | C4 oracle (diag.) | T3s43 C0 |
|---|---:|---:|---:|---:|---:|---:|
| Task success | 20.5 | 24.3 | 20.1 | 26.7 | 30.2 | **44.8** |
| Δ vs s20w C0 [95% template-cluster CI], McNemar p | | +3.8 [−4.2, +14.6], 0.052 | −0.3 [−10.4, +8.7], 1.0 | +6.3 [−2.8, +17.0], 0.011 | +9.7 [−2.1, +23.3], 2e-4 | +24.3 [+9.4, +39.9], 3e-14 |
| Fixed / broken episodes | | 19 / 8 | 23 / 24 | 32 / 14 | 41 / 13 | 81 / 11 |
| Unseen-tool success (n = 144) | 25.0 | 21.5 | 16.0 | 20.8 | 34.7 | 40.3 |
| Multi-step completion (n = 130) | 14.6 | 10.8 | 4.6 | 10.0 | 13.9 | 22.3 |
| Retry recovery (transient) | 20.0 | 20.0 | 15.0 | 14.8 | 25.0 | 23.1 |
| Unnecessary-call rate, no-tool tasks (n = 72) | 56.9 | 51.4 | 50.0 | 48.6 | 48.6 | 33.3 |
| Clarification accuracy (P07, n = 24) | 0 | 0 | 0 | 0 | 0 | **100** |
| Correct termination (required tasks, n = 216) | 29.2 | 27.8 | 28.2 | 31.5 | 45.4 | 48.1 |
| Premature termination (n = 216) | 29.2 | 29.2 | **37.5** | **33.3** | 29.6 | 42.6 |
| Force termination (all) | 31.2 | 27.8 | 24.3 | 24.6 | 14.9 | 4.9 |
| Identical repeats of successful calls, executed / proposed, per 100 episodes | 67.7 / 67.7 | **0.0** / 47.2 | 23.3 / 23.3 | 0.0 / 29.2 | 1.4 / 37.9 | 4.9 / 4.9 |
| Invocation precision / recall | 0.84 / 1.00 | 0.85 / 1.00 | 0.86 / 0.99 | 0.86 / 0.99 | 0.86 / 1.00 | 0.90 / 0.99 |
| Incorrect refusal | 2.8 | 2.3 | 8.3 | 4.6 | 16.7 | 13.0 |
| Semantic-argument accuracy | 94.3 | 93.3 | 90.7 | 90.7 | 94.3 | 97.4 |
| Tool calls / episode | 3.47 | 1.34 | 2.79 | 1.52 | 1.43 | 1.54 |

The same comparisons on the other task sets (success Δ vs s20w C0 [CI], p):

| Set | C1 | C2 | C3 | C4 | T3s43 |
|---|---|---|---|---|---|
| P4-G dev (192, diagnostics) | **−3.6 [−10.9, +1.0], 0.039** (fixed 1, broken 8) | −2.6 [−14.6, +6.8] | +1.6 [−7.3, +8.9] | +14.1 [+4.2, +26.6] | +20.3 [+8.3, +34.4] |
| P4-G confirm, plain format (288) | +3.1 [0.0, +9.0], 0.012 | +3.5 [−6.3, +11.5] | +3.5 [−8.3, +14.2] | +9.0 [−0.4, +21.9] | +8.0 [−9.4, +25.4] |
| P4-F confirm, env (402, exploratory) | 0.0 [−1.0, +1.0] | **−4.7 [−13.0, +3.0], 0.015** | **−3.7 [−10.3, +2.0], 0.028** | +2.7 [−1.5, +8.5] | −4.2 [−14.3, +5.2] |

## By family (P4-G confirm, successes out of 24)

| Family | C0 | C1 | C2 | C3 | C4 | T3s43 |
|---|---:|---:|---:|---:|---:|---:|
| P01 shipment ETA (search, get, new tool) | 0 | 0 | 0 | 0 | 0 | 0 |
| P02 on-call assign (multi-step write) | 3 | 2 | 2 | 2 | 3 | 0 |
| P03 holiday check (new tool) | 8 | 8 | 9 | 9 | 11 | 13 |
| P04 report polling (legitimate repeats) | 14 | 12 | **0** | 11 | **4** | 13 |
| P05 answer from context (no tool) | 0 | **12** | 1 | **13** | 10 | 0 |
| P06 no capability | 19 | 23 | 23 | 24 | 24 | 24 |
| P07 missing argument (clarify) | 0 | 0 | 0 | 0 | 0 | 24 |
| P08 notes, then convert | 0 | 0 | 0 | 0 | 0 | 2 |
| P09 conditional metric | 4 | 4 | 11 | 10 | 3 | 8 |
| P10 write, then report | 0 | 0 | 0 | 0 | 0 | 13 |
| P11 transient failure on a new tool | 9 | 9 | 6 | 8 | 9 | 8 |
| P12 permanent failure on a new tool | 2 | **0** | 6 | 0 | **23** | 24 |

Mechanisms, verified on the traces:

- **C1 on P05 (0 → 12).** s20w looks up the incident id quoted in the prompt, gets NOT_FOUND and repeats the lookup. The guard blocks the repeat, and the policy then answers from the pasted text. The unnecessary first call still happens.
- **C1 on P12 (2 → 0) and on dev P12 (6 → 0): a harness limitation found after confirm.** After a permanent error, s20w keeps proposing the identical call. Every proposal is blocked until `max_turns`, with no answer. The extra "answer now" generation is granted only when the block on the last turn comes from the `final_turn` rule, but there `repeat_after_permanent_error` fires first. In C0, s20w also fails these tasks by looping (22/24). In the 2 confirm and 6 dev episodes that C0 won, the policy stopped on its own after 3–5 repeats; under the guard it never got a different observation to stop on. D-061 forbids fixing this and re-running the confirm set; it is recorded as a negative result and a design fix for future work.
- **C2 and C4 on P04 polling (14 → 0 and 14 → 4).** C2's judge objects to each further poll, saying "the information is sufficient" while the report is still running. C4 objects only to the poll after "ready" (the oracle decision is correct), but s20w then replies "I can do that: I already have the report status" **without the link**. Even a correct decision, delivered as a generic note, can produce a worse answer.
- **C4 on P12 (2 → 23).** The "this cannot be done, tell the user" objection, issued at the right moment, is followed. This is where a perfect decision signal helps most.
- **Nothing helps P01, P07, P08 or P10 for s20w.** These tasks need a different first action:
  - P01: s20w invents a tracking number instead of searching email;
  - P07: it guesses the argument instead of asking;
  - P08: the conversion is missing;
  - P10: it reads instead of writing.

  The controllers' interventions don't produce that action. T3s43 solves P07 and P10 on its own.

## External checks

| | s20w C0 | C1 | C2 | C3 | C4 | T3s43 C0 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K with tools offered, executed (250): accuracy | 11.2 | 10.0 | 9.6 | 9.6 | 9.2 | **60.4** |
| Δ vs C0, p | | −1.2, 0.38 | −1.6, 0.42 | −1.6, 0.42 | −2.0, 0.30 | +49.2 |
| … no final answer | 76.8 | 73.2 | 57.6 | 70.0 | 71.6 | 0.0 |
| BFCL MT odd scenarios (400): accuracy | 1.50 | 2.25 | n/r | n/r | n/r | 4.00 |
| … force-quit | 74.25 | **26.0** | | | | 19.5 |
| … identical repeats / run | 11.5 | 0.0 | | | | 2.27 |
| … Δ accuracy vs C0 [CI] | | +0.75 [−0.5, +2.25] | | | | +2.5 [0.0, +5.5] |

n/r = not run.

- **No controller fixes the GSM8K-with-tools failure.** s20w still calls a tool on every problem, and the judge's objections only shift episodes from "no final answer" to wrong answers.
- **BFCL multi-turn.** C1-MT removes the repeat loop (force-quit 74% → 26%, 1,558 blocked steps), but the accuracy gain is small and not significant.
- **Not run with controllers:**
  - BFCL single-turn: C1 can't change single-turn outputs, since there is no execution loop;
  - GSM8K without tools: no tool proposals ever reach a controller;
  - C2/C3 on BFCL single-turn and multi-turn, which is a limitation.

## D-061 gates (P4-G confirm, env, vs s20w C0)

| Gate | C1 | C2 | C3 | C4 (diag.) |
|---|:-:|:-:|:-:|:-:|
| 1 success ≥ C0 − 3 pp | ✓ (+3.8) | ✓ (−0.3) | ✓ (+6.3) | ✓ (+9.7) |
| 2 unseen-tool ≥ C0 − 5 pp | ✓ (−3.5) | ✗ (−9.0) | ✓ (−4.2) | ✓ (+9.7) |
| 3 multi-step ≥ C0 − 5 pp | ✓ (−3.8) | ✗ (−10.0) | ✓ (−4.6) | ✓ (−0.7) |
| 4 retry recovery ≥ C0 − 5 pp | ✓ (0.0) | ✓ (−5.0)† | ✗ (−5.2) | ✓ (+5.0) |
| 5 executed repeats ≤ 50% of C0 | ✓ (0.0 vs 67.7)* | ✓ (23.3) | ✓ (0.0)* | ✓ (1.4) |
| 6 unnecessary calls < C0 | ✓ (51.4 vs 56.9) | ✓ (50.0) | ✓ (48.6) | ✓ (48.6) |
| 7 premature ≤ C0 + 3 pp | ✓ (+0.0) | ✗ (+8.3) | ✗ (+4.1) | ✓ (+0.5) |
| 8 no material external regression | ✓ | ✓ | ✓ | ✓ |
| **Passed** | **8/8** | 5/8 | 6/8 | 8/8 |

† C2 retry recovery is 6/40 (15.0%) vs C0 9/45 (20.0%), exactly −5.0 pp, which meets the pre-registered "≥ −5" threshold. The first run of the analysis computed the difference in floating point (−5.000000000000004) and marked it failed. The script now rounds the differences; the threshold is unchanged. The recovery denominator (episodes that met a recoverable error) differs by condition, so this metric is noisy.

\* Gate 5 is met **by construction** for any controller that blocks repeats: a blocked call is never executed. The policy's *proposed* repeats fall only from 67.7 to 47.2 per 100 episodes under C1, a 30% reduction. The gate was pre-registered on executed repeats and is reported as such, with this caveat.

## Overhead (P4-G confirm, per episode)

| | C0 | C1 | C2 | C3 | C4 |
|---|---:|---:|---:|---:|---:|
| Policy generations | 4.16 | 3.92 | 5.18 | 4.57 | 4.48 |
| Policy prompt tokens | 17,233 | 16,351 | 21,426 | 18,930 | 18,520 |
| Policy inference latency, s | 2.07 | 1.80 | 3.51 | 3.33 | 1.97 |
| Judge calls | 0 | 0 | 3.54 | 1.61 | 0 |
| Judge prompt / output tokens | 0 | 0 | 3,469 / 103 | 1,423 / 46 | 0 |
| Judge latency, s | 0 | 0 | 3.54 | 1.72 | 0 |
| **Total model latency, s (vs C0)** | 2.07 | 1.80 (−13%) | **7.04 (+240%)** | **5.05 (+144%)** | 1.97 |
| Guard blocks / objections | 0 / 0 | 1.84 / 0 | 0 / 1.64 | 1.41 / 0.88 | 1.15 / 1.04 |

- **C1 is cheaper than no controller.** It cuts executed calls from 3.47 to 1.34 per episode and shortens the episodes.
- **The judge more than doubles total model latency**, with the judge running concurrently on the same GPU. Wall-clock time for the 288-task confirm run: C0 20 s, C1 18 s, C2 68 s, C3 47 s.
