# Phase 4-F — Corrective SFT results (window 1, dev only)

The gates and the selection rule were frozen in D-058 before training. The dev results and the selection are recorded in D-059. **The dev gains did not replicate on confirm**: T3s43 vs s20w is −4.2 pp (env format) and −6.2 pp (plain), driven by unseen tools. See `P4F_final_comparison.md` and D-060.

## Runs

All four runs are LoRA r16 on top of s20w (`ckpt/p4e/S20w/merged`) with lr 1e-4, effective batch 16 and 60 steps. Every run has the same step budget.

| Run | Data | Train rows | Epochs | Train s | Train loss (mean) | Val loss @20/40/60 | Reload check |
|---|---|---:|---:|---:|---:|---|---|
| T1 | invocation only (first action supervised) | 747 | 1.28 | 1,043 | 0.173 | 0.080 / 0.060 / 0.055 | adapter diff 0.0, argmax 0.988 |
| T2 | invocation + termination (full trajectories) | 747 | 1.28 | 1,090 | 0.145 | 0.224 / 0.178 / 0.174 | adapter diff 0.0, argmax 0.990 |
| T3 | T2 + 300 mix20w replay rows, seed 42 | 1,032 | 0.93 | 1,008 | 0.140 | 0.160 / 0.107 / 0.104 | adapter diff 0.0, argmax 0.987 |
| T3s43 | same as T3, seed 43 | 1,032 | 0.93 | 1,007 | 0.138 | 0.160 / 0.125 / 0.119 | adapter diff 0.0, argmax 0.990 |

Each run's validation set contains only its own mixture, so the losses can't be compared across T1, T2 and T3. Peak reserved GPU memory was 13.5–14.7 GB per run.

## Dev results

The env and plain columns are 96 tasks each. "Unnec." is the unnecessary-call rate on the pooled 48 no-tool dev tasks. MT is BFCL Multi-Turn dev: 400 entries from the even scenarios. ST is BFCL Single-Turn dev (300). GSM-T is GSM8K with tools executed: 100 train-split items.

| Model | Env success | Plain success | Multi-step | Recovery | Unnec. | MT acc | MT force-term | ST | GSM-T | GSM8K (no tools) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 | 51.0 | 47.9 | 0.0 | 0.0 | 43.8 | 6.50 | 2.25 | 76.7 | 55 | 75.5 |
| s20w | 57.3 | 47.4 | 30.0 | 20.9 | 50.0 | 0.75 | 73.75 | 74.3 | 14 | 78.5 |
| T1 | 61.5 | 56.3 | 35.0 | 11.6 | 27.1 | 4.50 | 31.75 | 70.3 | 74 | 70.5 |
| T2 | 67.2 | 64.1 | 70.0 | 30.6 | 20.8 | 3.75 | 39.00 | 64.7 | 70 | 65.5 |
| T3 | 70.8 | 67.7 | 65.0 | 35.3 | 27.1 | 2.50 | 40.00 | 69.3 | 69 | 76.5 |
| **T3s43** | **72.9** | **66.2** | 57.5 | 32.6 | **14.6** | 3.25 | **21.75** | 68.7 | 70 | 72.5 |

Paired env-dev success vs s20w (cluster bootstrap CI over worlds):

| Model | Δ (pp) | 95% CI | McNemar p |
|---|---:|---|---:|
| T1 | +4.2 | [−3.7, +13.5] | 0.20 |
| T2 | +9.9 | [−5.7, +24.5] | 0.011 |
| T3 | +13.5 | [+2.6, +24.0] | 2.4e-5 |
| T3s43 | +15.6 | [+4.7, +27.6] | 6.0e-7 |

General-suite deltas vs s20w (D-045 thresholds):

| Model | GSM8K | IFEval | NQ-Open | Material regression? |
|---|---|---:|---:|---|
| T1 | −8.0 pp (p = 0.036) | −3.3 | −1.0 | yes, GSM8K |
| T2 | −13.0 pp (p = 0.0003) | 0.0 | −0.5 | yes, GSM8K |
| T3 | −2.0 pp | −1.3 | −1.5 | no |
| T3s43 | −6.0 pp (p = 0.096) | −0.7 | −0.5 | no, but the GSM8K delta exceeds the 3 pp magnitude without reaching p < 0.05 |

## Gates (D-058, dev)

| Gate | T1 | T2 | T3 | T3s43 |
|---|:-:|:-:|:-:|:-:|
| 1 success ≥ s20w − 3 | ✓ | ✓ | ✓ | ✓ |
| 2 multi-step ≥ s20w − 5 | ✓ | ✓ | ✓ | ✓ |
| 3 recovery ≥ s20w − 5 | ✗ | ✓ | ✓ | ✓ |
| 4 unnecessary ≤ 15% | ✗ | ✗ | ✗ | ✓ |
| 5 MT force-term ≤ 36.9% | ✓ | ✗ | ✗ | ✓ |
| 6 MT acc ≥ 4.50% | ✓ | ✗ | ✗ | ✗ |
| 7 BFCL ST ≥ 73.67% | ✗ | ✗ | ✗ | ✗ |
| 8 GSM-T ≥ 0.8 × E2 | ✓ | ✓ | ✓ | ✓ |
| 9 no general regression | ✗ | ✗ | ✓ | ✓ |
| **Passed** | 5/9 | 4/9 | 5/9 | **7/9** |

No candidate passes every gate. Under the pre-registered rule, T3s43 goes to the final window as "best failing", and T3 (the other seed) goes with it.

## Observations

- **Mixture.** Supervising full trajectories (T2/T3 vs T1) produced the largest multi-step gains: C1 search→get went from 0/8 to 8/8. Termination improved as well. Adding replay (T3 vs T2) removed T2's GSM8K regression (−13 → −2 pp) and kept the multi-step gains.
- **Seed variance is large.** T3 and T3s43 used identical data. Their results still differ by:
  - 12.5 pp in unnecessary calls (6 of 48 tasks);
  - 18 pp in MT force-termination;
  - 32 pp in repeat-after-success, plain format (40.9% vs 9.2%).

  With two seeds, the termination effect can't be attributed to the mixture rather than to the seed.
- **BFCL ST.** Every candidate moved further from E2: s20w scores 74.3 and the candidates 64.7–70.3. Gate 7 fails for all four.
- **BFCL MT.** Accuracy improves over s20w (0.75 → 2.5–4.5%) but stays below E2 (6.5%). Force-termination is down from 73.75% to 21.75–40%.
- **Selection.** All selection used dev data only. The confirm suites hadn't been run when T3s43 was selected.
