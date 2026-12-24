# Phase 4-F — Final comparison (confirmatory window)

Source: `results/P4F_comparison.json`, produced by `scripts/p4f_final_compare.py` from window w2 (gpu-node-1, 2026-12-24).

Every model ran once, in the same window, on the frozen P4-F confirm suites. T3s43 was selected on dev before this window ran (D-059), as "best failing": it passed 7 of the 9 D-058 gates. No candidate passed all nine.

**Bottom line: the corrective SFT does not hold up on confirm.**

- **What it fixes.** The repeat and termination loops are largely gone:
  - BFCL MT force-termination drops 76% → 18%;
  - env repeat-after-success drops 53% → 3%.

  GSM8K-with-tools execution recovers from 10% to 60%.
- **What it costs.** Env task success is lower than s20w in both formats:
  - env −4.2 pp, CI [−14.6, +5.7];
  - plain −6.2 pp, p = 0.005.

  The loss is concentrated on unseen tools. Multi-step completion drops by 13 pp. GSM8K without tools regresses materially (−8.5 pp, p = 0.024).
- **Gates.** T3s43 fails 6 of the 9 D-058 gates on confirm.

## Confirm suites

| Suite | n | Clusters / notes |
|---|---:|---|
| Env confirm (P4-F, seed 7101), env format | 402 | Template-cluster bootstrap. 188 prompts textually equal earlier holdout prompts, so the set is **exploratory**, not fully independent (D-058). |
| Env confirm, plain format | 402 | Same tasks, Qwen default prompt, BFCL-like |
| No-tool subset (E1, E2, F2) | 24 per format | Pooled n = 48 for gate 4 |
| GSM8K with tools, executed | 250 | The general-suite GSM8K test indices |
| BFCL MT confirm, odd scenarios | 400 | Scenario clusters |
| BFCL ST holdout | 3,175 | Same as P4/P4-E |
| General suite | gsm8k 200, ifeval 150, nq_open 200, tools_gsm 50, tools_nq 100 | D-045 thresholds |

## Headline table

| Model | Env succ. | Plain succ. | Multi-step (env) | Recovery (env) | Unnec. (pooled 48) | Correct term. (env) | Premature (env) | Force (env) | MT acc | MT force | ST holdout | GSM-T exec | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 36.1 | 42.3 | 17.2 | 0.0 | 60.4 | 40.6 | 54.4 | 0.0 | 2.75 | 0.25 | 70.05 | 74.0 | 83.0 |
| d020 | 38.1 | 44.0 | 18.9 | 0.0 | 29.2 | 50.3 | 43.7 | 0.0 | 3.75 | 2.0 | 74.14 | 56.0 | 75.0 |
| E2 | 30.8 | 42.3 | 15.6 | 0.0 | 22.9 | 42.1 | 52.8 | 0.0 | 3.50 | 1.25 | 75.21 | 62.8 | 75.0 |
| s20w | 55.7 | 54.0 | 32.8 | 61.5 | 33.3 | 65.4 | 12.3 | 10.2 | 1.25 | 76.0 | 72.44 | 10.4 | 78.5 |
| gs030 | 56.0 | 51.0 | 33.6 | 54.5 | 41.7 | 67.3 | 7.2 | 13.9 | 1.00 | 81.0 | 73.42 | 13.2 | 78.0 |
| T3 (seed 42) | 52.2 | 47.5 | 21.3 | 45.2 | 33.3 | 60.4 | 22.0 | 7.2 | 3.75 | 40.25 | 68.72 | 59.2 | 76.0 |
| **T3s43 (selected)** | **51.5** | **47.8** | **19.7** | **42.1** | **33.3** | **59.8** | **26.4** | **4.5** | **4.50** | **18.0** | **70.20** | **60.0** | **70.0** |

All values are %. "Correct", "premature" and "force" termination are the P4-F termination metrics (`scripts/p4f_metrics.py`):

- correct termination and premature termination are measured on the 318 required-tool tasks;
- force termination is measured on all 402 tasks.

## Paired comparisons (delta = new − ref, pp; 95% CI; McNemar p)

| Pair (ref → new) | Env | Plain | GSM-T exec | BFCL MT | BFCL ST holdout | GSM8K |
|---|---|---|---|---|---|---|
| s20w → T3s43 | −4.2 [−14.6, +5.7], 0.082 | −6.2 [−15.4, +2.5], 0.005 | +49.6 [+42.8, +56.4] | +3.25 [+0.75, +6.25], 0.002 | −2.24 [−3.43, −1.01], 3e-4 | **−8.5 [−15.5, −2.0], 0.024 (material)** |
| E2 → T3s43 | +20.7 [+11.2, +30.6] | +5.5 [−6.5, +17.3], 0.055 | −2.8 [−10.4, +4.8] | +1.0 [−1.25, +3.0] | **−5.01 [−6.33, −3.69] (material)** | −5.0 [−11.5, +1.5], 0.18 |
| s20w → T3 | −3.5 [−13.5, +7.0], 0.17 | −6.5 [−15.6, +2.3], 0.004 | +48.8 | +2.5 [+0.5, +5.0] | **−3.72 [−4.85, −2.58] (material)** | −2.5 [−8.5, +3.5] |
| T3 → T3s43 (seed only) | −0.75 [−3.2, +1.3] | +0.25 [−4.3, +4.2] | +0.8 | +0.75 | +1.48 [+0.6, +2.4] | −6.0 [−11.0, −1.0], 0.029 |
| E2 → s20w (P4-E reference) | +24.9 [+12.8, +37.5] | +11.7 [+0.25, +23.6] | −52.4 | −2.25 [−5.5, +0.5], 0.049 (material) | −2.77 [−3.97, −1.61] | +3.5 |

The material flags follow the D-045 thresholds.

## Where the env loss comes from (by split, env format)

| Split | n | s20w | T3s43 | T3 |
|---|---:|---:|---:|---:|
| holdout_id | 192 | 61.5 | 65.1 | 64.6 |
| holdout_unseen_family | 120 | 41.7 | 45.8 | 49.2 |
| holdout_unseen_tool | 90 | **62.2** | **30.0** | **30.0** |

On in-distribution and unseen-family tasks, the corrective SFT is ahead of s20w. On unseen tools it loses 32 pp. By family, T3s43 vs s20w:

- X1_timezone_answer: 19/30 vs 26/30;
- **X2_timezone_event: 7/30 vs 29/30**;
- X3: 1/30 for both.

In X2 the task requires a newly introduced timezone-conversion tool before the event is created. T3s43 skips the conversion and creates the event in local time. The dev split has no unseen-tool tasks, so dev selection could not detect this (D-058's dev set covers only the training distribution's tools).

## Confirmatory gates (D-058, reported only, not used for selection)

| Gate | T3s43 | T3 |
|---|:-:|:-:|
| 1 success ≥ s20w − 3 | ✗ (51.5 vs 52.7) | ✗ |
| 2 multi-step ≥ s20w − 5 | ✗ (19.7 vs 27.8) | ✗ |
| 3 recovery ≥ s20w − 5 | ✗ (42.1 vs 56.5) | ✗ |
| 4 unnecessary ≤ 15% | ✗ (33.3%, 16/48) | ✗ |
| 5 MT force-term ≤ ½ s20w | ✓ (18.0 vs ≤ 38.0) | ✗ (40.25) |
| 6 MT acc ≥ E2 − 2 | ✓ (4.50 vs ≥ 1.50) | ✓ |
| 7 BFCL ST ≥ E2 − 3 | ✗ (70.20 vs ≥ 72.21) | ✗ |
| 8 GSM-T ≥ 0.8 × E2 | ✓ (60.0 vs ≥ 50.2) | ✓ |
| 9 no general regression vs s20w | ✗ (GSM8K −8.5, p = 0.024) | ✓ |
| **Passed** | **3/9** | **2/9** |

Gate 6 passes only because E2's accuracy on the odd MT scenarios is low (3.5%, vs 6.5% on even). The absolute MT accuracy of every model is under 5%.

## Statistical notes

- Env n = 402 per format, but tasks cluster by template, so the env CIs are wide (about ±10 pp). The plain-format loss vs s20w is significant by McNemar (p = 0.005) and consistent in sign across both seeds.
- **Seed variance.** T3 and T3s43 (identical data) agree on env/plain success to within 1 pp. They differ on:
  - MT force-termination: 40.25 vs 18.0;
  - GSM8K: 76.0 vs 70.0, p = 0.029;
  - env repeat-after-success: 17.1 vs 3.1.

  Termination effects therefore depend heavily on the seed.
- **The confirm env set is exploratory**, since 188 of its 402 prompts duplicate earlier holdout prompts. The BFCL MT odd split, the GSM-T confirm items and the BFCL ST holdout were not used in any P4-F selection.
- **One post-hoc fix to the comparison script.** It was not a data change. On the first run the `--pairs` were given in new:ref order, so gate 9 came out null. It was rerun in the script's documented ref:new order. No numbers were otherwise changed.

## Conclusion

The targeted SFT treated the termination symptoms well. But on this confirm set it trades away the execution skills that s20w had over E2:

- multi-step completion;
- recovery;
- unseen-tool composition;
- BFCL ST.

It also does not reduce unnecessary calls on held-out templates. The F2 "required argument missing" template in confirm was not covered by the training templates, and every tool-trained model calls on it.

T3s43 is **not** a better starting point than s20w. **NO-GO for subsequent GRPO from any P4-F checkpoint** (D-060).
