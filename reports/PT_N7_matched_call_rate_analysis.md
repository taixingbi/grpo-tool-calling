# Paper 1 — N7: matched-call-rate analysis (registered N7-B analysis)

**Decision:** D-090.

**Code:** `paper1-post-training/eval/pt_n7b_analyze.py`.

**Freeze:** `results/PT_N7B_freeze.json`.
- **When:** dev-only selections and thresholds, frozen and committed (59b8737) **before** any eval analysis.
- **Code check:** the analysis code is unchanged since the freeze (verified).

**Results:** `results/PT_N7B_analysis.json`.

**Status:** diagnostic. The N2 eval (3,000 items; 2,250 tool) was inspected before. CIs are request-clustered (2,000 draws).

**Router family:** call iff the first-token score S1 ≥ τ; the tool is the model's **forced choice**. A calibrated single model uses its own score and choices; τ is always fitted on N2 dev.

## 1. Decision 2: forced-choice tool accuracy (all 2,250 tool items; NO_CALL impossible)

| Model | Forced-choice [95% CI] | K = 5 | 10 | 20 | 50 | 100 | Unseen tool | Held-out family | Flagged / unflagged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Base | 66.1 [62.9, 69.3] | 80.7 | 70.7 | 66.2 | 60.7 | 52.4 | 74.3 | 60.7 | 49.5 / 70.7 |
| S-conv | **82.4** [79.4, 85.0] | 89.6 | 86.2 | 82.7 | 77.6 | **75.8** | 88.3 | 77.3 | 69.9 / 85.8 |
| S-ctrl | 78.3 [75.1, 81.2] | 87.8 | 82.0 | 78.9 | 72.2 | 70.7 | 84.5 | 73.6 | 62.1 / 82.8 |
| S-HN | 81.7 [78.6, 84.4] | 89.8 | 85.1 | 82.9 | 77.8 | 72.9 | 86.7 | 76.5 | 68.5 / 85.3 |
| S-HN-cur | 77.3 [74.2, 80.2] | 85.1 | 82.9 | 79.3 | 71.8 | 67.3 | 82.9 | 69.6 | 63.9 / 81.0 |
| S-HN start | 81.7 [78.7, 84.4] | 89.8 | 85.6 | 82.7 | 77.6 | 73.1 | 86.5 | 76.7 | 68.2 / 85.4 |
| G-uni | 82.0 [78.9, 84.7] | 89.8 | 85.6 | 82.9 | 77.8 | 74.0 | 86.9 | 76.9 | 68.7 / 85.7 |
| G-dyn | 82.3 [79.3, 85.0] | 89.8 | 85.8 | 84.0 | 77.8 | 74.2 | 87.2 | 77.5 | 69.3 / 85.9 |
| G-anchor | 82.0 [79.0, 84.7] | 89.8 | 85.6 | 82.9 | 78.0 | 73.8 | 86.8 | 76.8 | 68.7 / 85.7 |

**Paired forced-choice differences (pp):**

| Comparison | Δ [95% CI] |
|---|---|
| S-conv − Base | **+16.2 [+14.1, +18.5]** (K = 50 + 100: +20.1) |
| S-HN − S-ctrl | +3.4 [+2.0, +5.0] |
| S-ctrl − S-conv | −4.0 [−5.4, −2.7] |
| **S-HN − S-conv** | **−0.7 [−2.1, +0.9]** (K = 50 + 100: −1.3 [−3.5, +0.9]) |
| G-uni − start | +0.3 [−0.1, +0.7] |
| G-dyn − start | +0.6 [+0.1, +1.1] |
| G-anchor − start | +0.3 [−0.1, +0.6] |
| S-HN-cur − S-HN | −4.4 [−6.1, −2.7] |
| merged start − LoRA S-HN | +0.0 |

**Registered R2:**
- **Test:** whether S-HN − S-conv or G-uni − start has a CI that excludes 0.
- **Result: neither does. No post-training variant beyond ordinary SFT improves tool discrimination.**
- **Note:** G-dyn's +0.6 has a CI just above 0. It was not part of R2 and is too small to matter.

**What this rules in and out:**
- **Ordinary SFT** is the step that improves discrimination.
- **Matched control vs hard negatives:** random-distractor data (S-ctrl) *hurts* discrimination relative to S-conv, and hard negatives recover it.
- **The selection-biased view was misleading:** greedy conditional accuracy (N7-A) suggested S-HN chose tools better. Forced choice on all tool items removes that selection bias.

## 2. Decision 1: call detection (all 3,000 items)

| Model | AUROC [95% CI] | AUPRC | AUROC K = 5 → 100 | AURC (coverage 0.3–1.0) |
|---|---|---:|---|---:|
| Base | 0.586 [0.544, 0.626] | 0.796 | 0.726 → 0.458 | 0.458 |
| S-conv | 0.659 [0.616, 0.699] | 0.835 | 0.736 → 0.599 | 0.264 |
| S-ctrl | 0.612 [0.570, 0.652] | 0.819 | 0.673 → 0.559 | 0.284 |
| **S-HN** | **0.870 [0.844, 0.897]** | **0.949** | 0.949 → 0.774 | **0.215** |
| S-HN-cur | 0.450 | 0.711 | 0.471 → 0.433 | 0.427 |
| S-HN start | 0.867 | 0.948 | 0.947 → 0.772 | 0.216 |
| G-uni / G-dyn / G-anchor | 0.864 / 0.867 / 0.864 | 0.946 / 0.948 / 0.946 | ≈ 0.947 → 0.769 | 0.215 / 0.214 / 0.215 |

**Reading:**
- **Hard-negative SFT's distinct contribution is Decision 1.** Its precision–recall and risk–coverage curves dominate S-conv and S-ctrl at every coverage.
- **GRPO** leaves Decision 1 unchanged.

**Figures:** `reports/figures/pt_n7b_call_pr.svg`, `pt_n7b_risk_coverage.svg`.

## 3. Matched call rates in both directions (τ fitted on dev)

| Direction | Router (eval) | Reference (greedy, eval) | Δ joint | Δ correct-tool | Δ NO_CALL |
|---|---|---|---|---|---|
| **Upward:** S-HN raised to S-conv's dev call rate (94.9%) | call 95.8%, joint 64.8, tool 81.5, NO_CALL 14.9 | S-conv: call 94.9%, joint 64.5, tool 81.6, NO_CALL 13.2 | +0.4 [−1.0, +1.8] | **−0.1 [−1.5, +1.5]** | +1.7 [−1.6, +4.9] |
| **Downward:** S-conv lowered to S-HN's dev call rate (66.2%) | call 69.6%, joint 62.1, tool 67.5, NO_CALL 45.7 | S-HN: call 67.6%, joint 71.9, tool 71.2, NO_CALL 73.9 | **−9.8 [−12.2, −7.4]** | −3.7 [−6.3, −1.3] | −28.1 [−33.1, −23.2] |

**Registered R1** (upward calibration explains S-HN vs S-conv):
- **Criteria:** Δ correct-tool within ±1.5 pp, and NO_CALL ≥ S-conv's.
- **Result: holds.**

**Together with the downward result:**
- **At high call rates:** S-HN ≈ S-conv (the same discrimination).
- **At lower call rates:** S-HN is far better, because its call score ranks tool vs NO_CALL items better.
- **The operating point is not the explanation:** the "abstention shift" of D-086 is not just an operating-point move. It is an operating-point move *plus* better call ranking.

**Matched grid** (each model at the same dev-fitted call rates; joint / correct-tool / NO_CALL):

| Dev call rate | S-conv | S-ctrl | S-HN | G-anchor |
|---|---|---|---|---|
| 0.70 | 63.3 / 70.8 / 40.9 | 60.1 / 66.7 / 40.4 | **72.2** / 72.5 / 71.2 | 72.2 / 72.8 / 70.7 |
| 0.80 | 64.4 / 75.5 / 31.1 | 61.3 / 72.7 / 27.3 | **72.7** / 78.0 / 56.9 | 72.7 / 78.2 / 56.4 |

GRPO arms coincide with their start at every matched rate. **Figure:** `pt_n7b_matched_call_rate.svg`.

**Threshold uncertainty:** a joint bootstrap (dev requests resampled and τ refitted, together with eval resampling; 1,000 draws) is reported for the combined-router comparisons (PT_N7_decoupled_router_comparison.md).

## 4. Calibration-only baseline (Method D)

**Gain from a dev-optimal threshold** (joint, greedy → calibrated):

| Model | Greedy → calibrated |
|---|---|
| Base | 50.8 → 51.3 |
| S-conv | 64.5 → 64.9 |
| S-ctrl | 61.1 → 61.1 |
| **S-HN** | **71.9 → 73.2** |
| S-HN start | 71.5 → 73.1 |
| G-uni | 72.4 → 73.0 |
| G-dyn | 72.3 → 73.0 |
| G-anchor | 72.4 → 73.0 |
| S-HN-cur | 57.3 → 57.9 |

**What this shows:**
- **Calibration helps little:** it is worth at most +1.6 pp.
- **It reproduces GRPO's gain:** calibrated S-HN matches calibrated GRPO.
- **It cannot close recipe gaps:** calibrated S-conv stays 8.3 pp below calibrated S-HN.

**Figure:** `pt_n7b_calibration_vs_posttraining.svg`.

## 5. Score caveat

Only the first-token score S1 is available (see PT_N7B_inference_results.md). A different score could change AUROC values, but not the forced-choice results, which do not use scores.
