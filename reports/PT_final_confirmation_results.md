# Paper 1 — Final confirmation results on confirm2 (D-095)

**Status:** **confirmatory**, in a limited sense.
- **The sealed confirm2 set was evaluated once,** after the method / protocol freeze `results/PT_confirm2_freeze.json` (written 15:52:52 UTC and pushed in b11bfd2 before any confirm2 output existed).
- **Every frozen method has complete outputs:** 30 methods; 26 output files validated; the four derived methods are computed from them.
- **Every sealed hash was verified** at analysis time.
- **The analysis code matched its frozen sha256.**

**Data:** `results/PT_confirm2_analysis.json`. **Figure:** `reports/figures/confirm2_primary.svg`. **Execution:** below.

**Single run:** one evaluation per model; three training seeds only for original SFT and original GRPO.

## Primary result (joint routing accuracy, 3,045 eligible items = 609 requests × 5 K; p034485 excluded)

| Contrast | Δ pp [95% CI] | bootstrap p | Holm (α 0.05) | All 610 requests (sensitivity) |
|---|---|---:|---|---|
| C1 original SFT vs base 1.5B | +16.35 [+14.38, +18.42] | 0.0000 | **rejected** | +16.36 [+14.36, +18.39] |
| C2 calibrated hard-negative SFT vs calibrated original SFT | -4.99 [-6.96, -3.02] | 0.0000 | **rejected** | -4.98 [-6.98, -2.98] |
| C3 best GRPO variant (anchoring; frozen from UTRB-v1, tie with uniform broken by the N7-B registered pair) vs its SFT start | +1.71 [+0.82, +2.63] | 0.0002 | **rejected** | +1.70 [+0.82, +2.62] |
| C4 original SFT vs Qwen 7B | +0.23 [-1.67, +2.07] | 0.8276 | not rejected | +0.23 [-1.64, +2.07] |
| C5 original SFT vs Kimi K3.1 | -1.12 [-3.12, +0.79] | 0.2660 | not rejected | -1.11 [-3.08, +0.82] |

Bootstrap p of 0.0000 means < 0.0001 (10,000 resamples). The sensitivity analysis with all 610 requests changes no conclusion.

**Reading:**
1. **C1 is confirmed:** SFT of the 1.5B model improves joint routing over its base by **+16.4 pp**.
2. **C2 is significant in the direction opposite to UTRB-v1.**
   - On UTRB-v1, calibrated hard-negative SFT led calibrated original SFT by +7.7 pp. On confirm2 it trails by **−5.0 pp**.
   - Confirm2's NO_CALL items are genuine dataset-irrelevance rows, built without request-matched "plausible" tools (N8).
   - On them original SFT abstains correctly 75.9% of the time (13% on UTRB-v1). The hard-negative arms over-abstain: correct-tool 66.6%, missed calls 28.2%.
   - **This confirms the UTRB caveat: the hard-negative / GRPO "joint gains" on UTRB-v1 were gains in agreement with the N2 NO_CALL convention, and they do not transfer.**
3. **C3: the anchoring GRPO arm gains a small +1.7 pp over its SFT start.** Its forced choice is unchanged (88.6 vs 88.1). The gain comes from a call-decision shift toward calling (missed calls 28.2 → 20.5%).
4. **C4 and C5: original SFT is statistically indistinguishable from the 7B (+0.2) and from Kimi (−1.1)** on overall joint accuracy. Kimi again has by far the best tool selection (95.6 vs 88.0 correct tool) but abstains less (NO_CALL 70.5 vs 75.9).

## All frozen methods (eligible items; single run each)

| Method | Overall | NO_CALL | Correct tool | Wrong tool | Missed call | Unnecessary call | K=5 | K=10 | K=20 | K=50 | K=100 | Seen | Unseen | Held-out fam. (8 req.) | High density | Call AUROC | Forced choice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Calibrated original SFT (dev threshold on S1) | 85.3 | 89.2 | 81.5 | 6.7 | 11.8 | 10.8 | 90.8 | 88.5 | 86.0 | 82.8 | 78.7 | 85.4 | 77.9 | 87.5 † | 69.5 | — | 89.1 |
| Original SFT seed 43 | 83.2 | 78.8 | 87.5 | 8.5 | 3.7 | 21.1 | 91.0 | 86.0 | 83.9 | 78.7 | 76.2 | 89.6 | 85.7 | 87.5 † | 77.8 | 0.946 | 89.2 |
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 83.0 | 70.5 | 95.6 | 3.8 | 0.6 | 29.5 | 88.3 | 87.8 | 84.2 | 79.0 | 75.7 | 94.7 | 96.1 | 100.0 † | 90.3 | — | n/a |
| SFT -> GRPO (D, step 50) | 82.9 | 78.1 | 87.8 | 9.3 | 2.7 | 21.8 | 90.8 | 86.9 | 84.1 | 78.2 | 74.7 | 89.8 | 85.9 | 90.0 † | 78.4 | 0.948 | 89.0 |
| Matched-control SFT (N3) | 82.6 | 83.5 | 81.8 | 8.2 | 9.7 | 16.5 | 89.2 | 86.9 | 82.8 | 78.0 | 76.3 | 85.3 | 79.1 | 75.0 | 69.2 | 0.939 | 86.7 |
| Filtered GRPO (D2, step 50) | 82.6 | 77.2 | 88.0 | 9.3 | 2.4 | 22.6 | 90.5 | 87.0 | 84.1 | 77.7 | 73.9 | 90.2 | 85.9 | 92.5 † | 79.2 | 0.947 | 89.4 |
| Original SFT seed 44 | 82.6 | 77.8 | 87.4 | 9.1 | 3.3 | 21.8 | 91.1 | 86.9 | 84.9 | 77.7 | 72.4 | 89.8 | 85.4 | 87.5 † | 78.4 | 0.941 | 89.3 |
| Label-anchoring GRPO (N4, step 25) | 81.9 | 91.1 | 72.8 | 6.6 | 20.5 | 8.8 | 85.4 | 83.6 | 82.6 | 81.3 | 76.8 | 78.2 | 69.2 | 50.0 | 66.8 | 0.941 | 88.6 |
| Original SFT (seed 42) | 81.9 | 75.9 | 88.0 | 9.3 | 2.4 | 24.0 | 89.8 | 86.4 | 83.6 | 76.3 | 73.4 | 90.1 | 86.0 | 90.0 † | 78.9 | 0.948 | 89.1 |
| Qwen2.5-7B-Instruct (shared service) | 81.7 | 80.3 | 83.1 | 8.9 | 7.6 | 19.7 | 87.7 | 86.2 | 82.6 | 77.2 | 74.7 | 85.8 | 80.6 | 85.0 | 71.3 | 0.922 | 87.9 |
| Uniform GRPO (N4, step 25) | 81.6 | 91.3 | 71.9 | 6.7 | 21.3 | 8.6 | 85.2 | 83.2 | 82.8 | 80.8 | 76.0 | 77.7 | 68.3 | 45.0 | 66.5 | 0.941 | 88.6 |
| Dynamic-sampling GRPO (N4, step 50) | 81.1 | 92.3 | 69.8 | 6.2 | 24.0 | 7.6 | 85.5 | 82.8 | 81.1 | 79.8 | 76.2 | 74.9 | 67.0 | 37.5 | 63.5 | 0.942 | 88.5 |
| Calibrated hard-negative SFT (dev threshold on S1) | 80.4 | 93.4 | 67.2 | 6.5 | 26.3 | 6.6 | 84.4 | 81.8 | 80.0 | 79.0 | 76.7 | 73.1 | 63.5 | 40.0 | 61.9 | — | 88.4 |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 80.4 | 93.4 | 67.2 | 6.5 | 26.3 | 6.6 | 84.4 | 81.6 | 80.1 | 78.8 | 76.8 | 73.1 | 63.5 | 40.0 | 61.6 | — | 88.6 |
| Hard-negative SFT (N3) | 80.3 | 94.0 | 66.6 | 5.1 | 28.2 | 6.0 | 84.6 | 81.6 | 80.1 | 78.7 | 76.7 | 72.5 | 63.0 | 37.5 | 61.1 | 0.941 | 88.4 |
| Hard-negative SFT, merged (GRPO start) | 80.2 | 93.8 | 66.6 | 5.3 | 28.2 | 6.1 | 83.9 | 81.8 | 80.3 | 78.5 | 76.7 | 72.3 | 63.0 | 40.0 | 61.4 | 0.941 | 88.1 |
| Combined router: S-HN detector + original-SFT chooser | 80.2 | 93.4 | 66.9 | 6.8 | 26.3 | 6.6 | 84.2 | 81.3 | 80.6 | 78.2 | 76.7 | 73.1 | 62.9 | 40.0 † | 62.4 | — | 89.1 |
| Original GRPO seed 44 (step 150) | 74.2 | 69.2 | 79.1 | 13.6 | 5.7 | 30.0 | 84.1 | 80.1 | 75.2 | 66.2 | 65.2 | 81.8 | 77.2 | 70.0 † | 69.2 | 0.879 | 82.8 |
| Extended GRPO (C, step 300) | 73.6 | 66.3 | 80.9 | 13.8 | 3.8 | 32.8 | 84.1 | 80.8 | 75.2 | 65.3 | 62.6 | 84.1 | 78.9 | 67.5 † | 69.5 | 0.894 | 83.4 |
| Original GRPO seed 43 (step 150) | 72.5 | 64.9 | 80.0 | 14.1 | 4.4 | 34.3 | 81.3 | 79.6 | 72.6 | 65.3 | 63.4 | 82.6 | 78.4 | 67.5 † | 70.0 | 0.882 | 83.0 |
| Original GRPO from base (C, step 150) | 70.0 | 60.1 | 79.9 | 15.1 | 3.0 | 38.4 | 80.1 | 77.5 | 70.3 | 61.9 | 60.1 | 83.2 | 77.9 | 65.0 † | 69.7 | 0.873 | 82.3 |
| Qwen2.5-1.5B-Instruct (base) | 65.5 | 56.5 | 74.6 | 16.1 | 6.6 | 41.1 | 72.6 | 72.6 | 66.8 | 58.0 | 57.8 | 76.6 | 73.5 | 62.5 | 64.9 | 0.829 | 79.5 |
| bge-m3 embedding routing | 54.0 | 28.4 | 79.7 | 13.7 | 6.6 | 71.6 | 63.2 | 59.3 | 52.7 | 48.9 | 45.8 | 82.9 | 75.8 | 100.0 | 71.6 | — | 83.6 |
| Curriculum SFT (N3) | 42.0 | 2.4 | 81.8 | 15.1 | 2.0 | 87.3 | 45.3 | 43.8 | 43.0 | 40.6 | 37.4 | 83.2 | 80.9 | 77.5 | 71.1 | 0.615 | 83.8 |
| Supervised two-stage LR, lexical + bge-m3 features | 39.5 | 0.0 | 79.1 | 20.9 | 0.0 | 100.0 | 39.9 | 39.7 | 39.2 | 39.2 | 39.4 | 78.2 | 79.9 | 80.0 † | 70.5 | — | 79.1 |
| BM25 lexical routing | 36.3 | 0.0 | 72.7 | 27.3 | 0.0 | 100.0 | 36.3 | 36.3 | 36.3 | 36.3 | 36.3 | 71.5 | 73.6 | 75.0 | 64.0 | — | 72.7 |
| Supervised two-stage LR, lexical features | 36.3 | 0.0 | 72.7 | 27.3 | 0.0 | 100.0 | 36.3 | 36.3 | 36.3 | 36.3 | 36.3 | 71.5 | 73.6 | 75.0 † | 64.0 | — | 72.7 |
| Keyword overlap routing | 31.6 | 0.0 | 63.4 | 36.6 | 0.0 | 100.0 | 34.8 | 31.5 | 30.4 | 30.5 | 30.9 | 65.0 | 61.9 | 65.0 | 55.1 | — | 63.4 |
| Random (NO_CALL at the training prior) | 17.4 | 28.5 | 6.3 | 66.4 | 27.3 | 71.5 | 21.4 | 19.5 | 15.4 | 18.9 | 12.0 | 6.3 | 6.4 | 5.0 † | 6.0 | — | 7.7 |
| Random (uniform over candidates + NO_CALL) | 6.8 | 6.6 | 7.0 | 85.3 | 7.7 | 93.4 | 16.9 | 9.0 | 5.8 | 1.8 | 0.5 | 6.3 | 7.3 | 12.5 | 5.1 | — | 7.7 |

† the model's training contains the held-out-family tools; held-out family = 8 requests (40 items), descriptive only. Forced choice: tool items (1,520); n/a = Kimi (no constrained decoding) and derived routers repeat their chooser.

**Calibrated original SFT** (N2-dev threshold, frozen) has the best overall joint accuracy on confirm2, 85.3. This is **not** a registered contrast: the nominal ranking of the top methods (within about 3 pp of each other) is descriptive.

## Secondary (descriptive; no multiplicity claim)

| Forced choice vs original SFT | Δ pp [95% CI] |
|---|---|
| Qwen2.5-1.5B-Instruct (base) | -9.61 [-11.84, -7.43] |
| Original SFT seed 43 | +0.13 [-0.92, +1.25] |
| Original SFT seed 44 | +0.20 [-0.79, +1.25] |
| Original GRPO from base (C, step 150) | -6.78 [-8.68, -4.93] |
| Original GRPO seed 43 (step 150) | -6.05 [-7.96, -4.21] |
| Original GRPO seed 44 (step 150) | -6.25 [-8.16, -4.41] |
| Extended GRPO (C, step 300) | -5.66 [-7.50, -3.88] |
| Matched-control SFT (N3) | -2.37 [-3.95, -0.72] |
| Hard-negative SFT (N3) | -0.72 [-2.30, +0.92] |
| Curriculum SFT (N3) | -5.33 [-7.24, -3.55] |
| SFT -> GRPO (D, step 50) | -0.07 [-0.39, +0.26] |
| Filtered GRPO (D2, step 50) | +0.33 [-0.07, +0.79] |
| Hard-negative SFT, merged (GRPO start) | -0.99 [-2.50, +0.59] |
| Uniform GRPO (N4, step 25) | -0.46 [-1.97, +1.12] |
| Dynamic-sampling GRPO (N4, step 50) | -0.53 [-2.04, +1.05] |
| Label-anchoring GRPO (N4, step 25) | -0.46 [-1.97, +1.18] |
| Qwen2.5-7B-Instruct (shared service) | -1.18 [-3.36, +1.05] |
| Random (uniform over candidates + NO_CALL) | -81.38 [-84.67, -77.96] |
| Random (NO_CALL at the training prior) | -81.38 [-84.67, -77.96] |
| Keyword overlap routing | -25.72 [-30.26, -21.32] |
| BM25 lexical routing | -16.38 [-20.86, -11.97] |
| bge-m3 embedding routing | -5.46 [-9.01, -2.04] |
| Supervised two-stage LR, lexical features | -16.38 [-20.86, -11.97] |
| Supervised two-stage LR, lexical + bge-m3 features | -9.93 [-13.75, -6.32] |
| Calibrated original SFT (dev threshold on S1) | +0.00 [+0.00, +0.00] |
| Calibrated hard-negative SFT (dev threshold on S1) | -0.72 [-2.30, +0.92] |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | -0.46 [-1.97, +1.18] |
| Combined router: S-HN detector + original-SFT chooser | +0.00 [+0.00, +0.00] |

| Group | Metric | Mean | SD | Seeds 42 / 43 / 44 |
|---|---|---:|---:|---|
| sft_orig (3 seeds) | overall | 82.55 | 0.63 | 81.9 / 83.2 / 82.6 |
| sft_orig (3 seeds) | no_call | 77.49 | 1.50 | 75.9 / 78.8 / 77.8 |
| sft_orig (3 seeds) | correct_tool | 87.63 | 0.29 | 88.0 / 87.5 / 87.4 |
| sft_orig (3 seeds) | k100 | 74.00 | 1.96 | 73.4 / 76.2 / 72.4 |
| sft_orig (3 seeds) | forced_choice | 89.19 | 0.10 | 89.1 / 89.2 / 89.3 |
| grpo_orig (3 seeds) | overall | 72.19 | 2.10 | 70.0 / 72.5 / 74.2 |
| grpo_orig (3 seeds) | no_call | 64.75 | 4.59 | 60.1 / 64.9 / 69.2 |
| grpo_orig (3 seeds) | correct_tool | 79.67 | 0.51 | 79.9 / 80.0 / 79.1 |
| grpo_orig (3 seeds) | k100 | 62.89 | 2.58 | 60.1 / 63.4 / 65.2 |
| grpo_orig (3 seeds) | forced_choice | 82.72 | 0.38 | 82.3 / 83.0 / 82.8 |


**Forced-choice discrimination:**
- SFT-derived arms are within ±0.5 pp of original SFT (89.1).
- The 7B is −1.2 [−3.4, +1.1].
- GRPO from base is −6.8 [−8.7, −4.9]; bge-m3 −5.5 [−9.0, −2.0]; the base model −9.6 [−11.8, −7.4].
- UTRB-v1's "no recipe beats SFT on discrimination" is reproduced.

**Scale:** joint accuracy at K = 5 → 100:

| Method | K = 5 | K = 100 |
|---|---:|---:|
| Original SFT | 89.8 | 73.4 |
| 7B | 87.7 | 74.7 |
| Kimi | 88.3 | 75.7 |

The degradation with K is similar across the three on confirm2.

## Execution (D-095)

| Item | Value |
|---|---|
| Freeze | `results/PT_confirm2_freeze.json` (b11bfd2), before any output. Addendum `results/PT_confirm2_freeze_addendum.json` records the user's revised Kimi approval (cap $30), with no change to methods or contrasts. |
| Pre-stop checks | All 17 local checkpoint sha256 values and both merged bases matched the freeze. Restore preflight OK. 338 GB disk free. |
| Local window `confirm2_w1` | 15:53:58 → 16:37:23 UTC; 17 models × (3,050 joint + 3,050 forced) = 103,700 requests; 0 failures |
| **Shared 7B downtime** | **2,583 s (43.1 min)**, within the 60-minute limit (watchdog 55) |
| GPU | Peak 21,955 MiB; ≤ 78 °C |
| Restoration | Close script: health 200, model listed, test inference, 20,205 MiB. Independently re-verified: health 200, model listed, "OK", 20,207 MiB, new listener PID (relaunched from the original command). |
| Qwen 7B (shared service) | 3,050 items joint + forced, 8 workers, 639 s, 0 skipped. The service stayed healthy. |
| Kimi K3.1 | 3,050 / 3,050 successful, 0 failures; 1,672 s. **Estimated $21.01** (K3 proxy prices; not billing), under the user-approved **$30 cap**. The pre-run estimate in the plan ($13–15) was wrong; the dry run ($25.73) was reported and a revised cap approved before running. |
| CPU routers | Frozen N2-dev thresholds (no retuning); bge-m3 request embeddings on CPU (610 texts, revision 5617a9f6) |
| Disclosure | The Kimi runner prints aggregate outcome counts at the end. One such line (Kimi's unnecessary-call count) was displayed before the registered analysis ran. The analysis was already frozen and hash-checked, so nothing depended on it. |

## Limitations (specific to this confirmation)

- **Single run:** one evaluation per model, and single training seeds except original SFT / GRPO.
- **Held-out families:** this track has 8 requests (descriptive only).
- **Labels:** confirm2 labels are rule-derived (N8), not human-validated.
- **The best GRPO arm** was frozen from UTRB-v1 (a tie broken by the earlier registered pair).
- **Kimi:** joint only; proxy pricing.
