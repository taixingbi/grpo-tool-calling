# P4-E — Final comparison

**Protocol.**
- Checkpoints were selected on dev only (D-052, D-053, D-055, D-056) before the final window.
- The final window (w4) ran once and used the P4-E confirmatory set (`data/processed/p4e/confirm_tasks.jsonl`, 402 tasks), which was frozen before any P4-E training (D-050).

**Confirmatory set** (`data/processed/p4e/confirm_tasks.jsonl`):

| split | tasks | content |
|---|---|---|
| holdout_id | 192 | core families with new worlds |
| holdout_unseen_family | 120 | families absent from training |
| holdout_unseen_tool | 90 | tools absent from training |

- It shares no worlds with any P3 split. 161 prompts are textually identical to P3 holdout prompts, but their worlds and answers differ.
- The original P4 holdouts were not used.

**Sources.**
- Raw numbers: `results/P4E_comparison.json`, produced by `scripts/p4e_final_compare.py`.
- Statistics: paired McNemar exact tests, plus a 95% bootstrap CI clustered by task template.

## Models

| id | what | role |
|---|---|---|
| e2 | Phase 2 SFT (frozen) | start / reference |
| **s20w** | E2 + balanced Execution SFT (mix20 + xLAM/When2Call replay) | selected SFT (D-055) |
| **gs030** | s20w + GRPO (R4), step 30 | selected GRPO (D-056, pre-registered rule) |
| gs010 | s20w + GRPO, step 10 | exploratory (lowest dev over-calling) |
| ge010 | E2 + GRPO (R4), step 10 | fallback GRPO (stopped at step 15) |
| base | Qwen2.5-1.5B-Instruct | frozen reference (env-only) |
| s20 | E2 + mix20 (round 1; failed the BFCL gate) | env-only |
| d020 | Phase 4 arm D (E2 + GRPO R3) | frozen reference (env-only) |
| e | Phase 4 original Execution SFT | frozen reference (env-only) |
| f030 | Phase 4 arm F (E + GRPO) | frozen reference (env-only) |

- Every model was served in this window for the dev and confirmatory rollouts.
- For env-only models, general-suite and BFCL numbers come from earlier windows (cross-window): Phase 4 window 6, and P4-E window 1 for s20.
- Same-model values match across windows: E2 BFCL ST is 76.67% in both, and GSM8K is 74.5% then 75.5%.

## Confirmatory set: task success

| model | all (n = 402) | holdout_id (192) | unseen family (120) | unseen tool (90) |
|---|---|---|---|---|
| base | 35.1 | 41.1 | 33.3 | 24.4 |
| e2 | 30.8 | 34.9 | 30.0 | 23.3 |
| d020 | 37.8 | 40.6 | 30.8 | 41.1 |
| e | 33.6 | 37.0 | 28.3 | 33.3 |
| f030 | 36.3 | 39.1 | 34.2 | 33.3 |
| ge010 | 33.3 | 36.5 | 28.3 | 33.3 |
| s20 | 48.0 | 47.9 | 39.2 | 60.0 |
| **s20w** | **57.0** | 61.5 | **43.3** | **65.6** |
| **gs030** | 56.2 | **62.0** | 40.8 | 64.4 |
| gs010 | 56.5 | 60.9 | 43.3 | 64.4 |

**Paired comparisons** (Δ pp, template-cluster 95% CI, McNemar p):

| comparison | all | holdout_id | unseen family | unseen tool |
|---|---|---|---|---|
| e2 → s20w | **+26.1 [+14.0, +38.4], p 4e-20** | +26.6 [+6.8, +45.8] | +13.3 [−1.6, +31.9], p 0.002 | +42.2 [+20.2, +64.1] |
| e2 → gs030 | **+25.4 [+13.5, +37.5], p 2e-19** | +27.1 [+6.8, +46.4] | +10.8 [−3.4, +29.4], p 0.007 | +41.1 [+18.9, +63.3] |
| e2 → gs010 | +25.6 [+13.9, +37.9] | +26.0 | +13.3 [0.0, +31.1] | +41.1 |
| **s20w → gs030 (GRPO effect)** | **−0.75 [−3.0, +1.0], p 0.61** | +0.5 | −2.5 | −1.1 |
| s20w → gs010 | −0.5 [−2.2, +1.3], p 0.77 | −0.5 | 0.0 | −1.1 |
| e2 → ge010 (fallback GRPO) | +2.5 [0.0, +5.2], p 0.02 | +1.6 | −1.7 | +10.0 [+3.4, +17.1] |
| e → s20w (vs original Exec SFT) | +23.4 [+13.8, +33.3], p 2e-21 | +24.5 | +15.0 | +32.2 |
| d020 → gs030 (vs P4 best arm) | +18.4 [+7.8, +28.9], p 7e-13 | +21.4 | +10.0 | +23.3 |
| f030 → gs030 | +19.9 [+10.4, +29.8] | +22.9 | +6.7 (n.s.) | +31.1 |

Two findings stand out:
- **The gain comes from balanced Execution SFT.** It replicates on the confirmatory set, including the unseen-tool split, and its cluster CI excludes 0.
- **GRPO adds nothing on the confirmatory set.** The +5.2 pp dev gain of gs030 over s20w does not replicate (−0.75 pp, CI [−3.0, +1.0]), and neither does the fallback GRPO's dev gain beyond +2.5 pp.

## Confirmatory set: behaviour (all splits, n = 402)

| model | unnecessary calls (no-tool, n = 24) | incorrect refusals | semantic args | invented optionals | multi-step | recovery | unintended state change | max-turn stops |
|---|---|---|---|---|---|---|---|---|
| base | 41.7 | 6.6 | 92.0 | 30.5 | 16.4 | 0 | 0.5 | 0 |
| e2 | **0.0** | 32.8 | 91.9 | 18.3 | 14.8 | 0 | 0.5 | 0 |
| d020 | 20.8 | 19.8 | 92.8 | 25.1 | 22.1 | 0 | 0.8 | 0 |
| e | 87.5 | 4.0 | 75.3 | 18.3 | 10.7 | 18.9 | 8.7 | 93 |
| f030 | 79.2 | 7.9 | 79.6 | **5.3** | 13.1 | 31.7 | 8.0 | 65 |
| ge010 | 20.8 | 27.5 | 92.6 | 18.4 | 19.7 | 0 | 0.5 | 0 |
| s20 | 66.7 | **0.0** | 89.3 | 11.9 | 33.6 | 38.7 | 3.0 | 67 |
| **s20w** | 37.5 | 1.9 | 91.4 | 11.0 | **35.2** | **64.9** | 1.7 | 37 |
| **gs030** | 37.5 | 1.9 | **92.9** | 11.5 | 34.4 | 52.2 | 2.0 | 58 |
| gs010 | 37.5 | 0.8 | 92.7 | 10.9 | 33.6 | 57.1 | 1.2 | 37 |

Target families on the confirmatory holdout_id split (out of 8):

| model | C1 | C2 | G1 | G6 |
|---|---|---|---|---|
| e2, base, d020, ge010 | 0 | 0 | 0 | 0 |
| e | 5 | 1 | 8 | 5 |
| f030 | 3 | 1 | 8 | 5 |
| s20, s20w, gs030, gs010 | 4 | 0 | 8 | 8 |

## Against the P4-E provisional targets (selected models vs E2)

| target | s20w | gs030 |
|---|---|---|
| keep multi-step and retry gains | ✓ multi-step 14.8 → 35.2%; recovery 0 → 64.9%; G1/G6 8/8 | ✓ 34.4%; 52.2% |
| fewer unnecessary calls than original E | ✓ 37.5% vs 87.5% (confirm), 33% vs 83% (dev) | ✓ 37.5% |
| better task success than the start | ✓ +26.1 pp (CI excludes 0) | ✓ +25.4 pp |
| BFCL single-turn within −3 pp | ✓ −2.33 pp (p 0.30) | ✓ −2.33 pp |
| no material regression (D-045) | ✗ **BFCL multi-turn −3.75 pp** (4.88 → 1.12%, p 5e-6; threshold −2) | ✗ −4.12 pp |

Details are in `reports/P4E_capability_drift.md`. Briefly:
- GSM8K, IFEval and NQ show no material regression.
- On BFCL multi-turn, s20w and gs030 are force-terminated in 546 and 610 of 800 runs (E2: 19), because they keep issuing calls.
- With tools available, GSM8K accuracy falls from 46% to 0%, because every answer begins with an irrelevant tool call.
- The over-calling that the environment no longer shows (33–38% on 24 no-tool tasks) persists outside it.

## Best checkpoint

- **Under the pre-registered rules, the final model is gs030.**
- gs030 and s20w are statistically indistinguishable on the confirmatory set: −0.75 pp, CI [−3.0, +1.0]. They are also indistinguishable on every capability benchmark: GRPO effect on BFCL ST 0.0 pp, MT −0.4 pp, GSM8K −3.0 pp (p 0.11).
- gs030 has more max-turn stops (58 against 37).
- **The practical recommendation is s20w.** It needs one training stage instead of two and has the same quality.
  - This preference is a parsimony judgement made after seeing the confirmatory results. It is not a confirmatory finding.

## Uncertainty and limitations

- **One seed per configuration.** The cluster CIs over 24–31 template families are wide (±12 pp for the main effect).
- **The no-tool slices are small:** 24 tasks on dev and on the confirmatory set.
- **The confirmatory set is in-distribution in format.** It comes from the same generator and tool set as the training demonstrations. holdout_id shares families with training, so the confirm gains measure execution skill in this environment. The external benchmarks show the cost: BFCL MT and tools_gsm.
- **Cross-window comparisons:** general and BFCL figures for the env-only references are cross-window. Same-model checks agree, but the values are marked `cross_window` in the JSON.
- **The selection rule ignored over-calling** for GRPO checkpoints. That rule picked gs030, although dev over-calling rose under GRPO.
