# Paper 1 — N5: controlled comparison (pilot)

**Decisions:** D-086 (SFT arms) and D-087 (GRPO arms).

**Status:** complete for the registered pilot arms, with one seed each.

**Evaluation:**
- **N2 eval:** 600 requests × 5 K; request-clustered CIs. It was inspected in D-086, so it is **not a confirmatory set** for the GRPO comparison.
- **Earlier benchmarks:** descriptive only; Kimi is included only on identical items (Paper 1 confirm hard; Baseline scale K = 50 / 100), from existing predictions.

## Main table (%)

| # | Arm | N2 joint | N2 correct-tool | N2 NO_CALL | Paper 1 confirm hard (300) | Baseline scale K = 50 / 100 |
|---|---|---:|---:|---:|---:|---|
| 1 | Frozen base 1.5B | 50.8 | 63.2 | 13.7 | 56.7 | 53.7 / 52.0 |
| 2 | Conventional SFT (S-conv) | 64.5 | **81.6** | 13.2 | **77.7** | **75.3 / 71.7** |
| 3 | Conventional GRPO (G-conv, from base) | 54.8 | 69.6 | 10.3 | 65.0 | 62.3 / 55.0 |
| 4 | Conventional SFT + GRPO | not re-evaluated (≈ SFT, D-082) | — | — | — | — |
| 5 | Hard-negative SFT (S-HN; LoRA / merged start) | 71.9 / 71.5 | 71.2 / 70.9 | 73.9 / **73.2** | 49.0 | 72.3 / 69.3 · 73.0 / 68.7 |
| 5b | Matched control SFT (S-ctrl) | 61.1 | 74.9 | 19.7 | 66.0 | 69.7 / 66.3 |
| 5c | Curriculum SFT (S-HN-cur) | 57.3 | 75.2 | 3.7 | 72.7 | 45.0 / 45.0 |
| 6 | S-HN + conventional GRPO (G-uni, step 25) | **72.4** | 74.8 | 65.2 | 55.0 | 74.7 / 71.0 |
| 7 | Difficulty-aware GRPO from base | not planned | | | | |
| 8a | S-HN + GRPO with dynamic sampling (G-dyn, step 50) | 72.3 | 73.6 | 68.5 | 52.3 | 73.3 / 70.3 |
| 8b | S-HN + GRPO with label anchoring (G-anchor, step 25) | **72.4** | 74.9 | 65.1 | 55.0 | 74.7 / 71.3 |
| 9 | Frozen Qwen2.5-7B | not evaluated on N2 | | | 70.3 | 71.7 / 68.0 |
| 10 | Kimi K3.1 | no N2 predictions (no new calls) | | | **90.7** | **83.3 / 82.3** |

## SFT contribution (D-086)

| Comparison | Overall | Tool items | NO_CALL | Missed call | Wrong tool |
|---|---|---|---|---|---|
| S-HN − S-ctrl | +10.7 [+7.9, +13.7] | **−3.7 [−6.0, −1.5]** | +54.1 | +7.2 | −3.2 |
| S-HN-cur − S-HN | −14.6 | — | NO_CALL collapses to 3.7% (confounded by label order) | — | — |

## GRPO contribution (D-087; pp, paired, request-clustered 95% CI)

| Comparison | Overall | Correct-tool (tool items) | NO_CALL (no-call items) | K = 50 + 100 | Unseen tool | Held-out family |
|---|---|---|---|---|---|---|
| G-uni − start | +0.9 [−0.0, +1.9] | +3.9 [+3.0, +4.8] | −8.0 [−10.3, −6.0] | +0.0 [−1.5, +1.6] | +3.6 [+2.1, +5.1] | +4.4 [+2.8, +6.1] |
| G-dyn − start | +0.8 [+0.0, +1.6] | +2.7 [+1.8, +3.6] | −4.7 [−6.4, −3.1] | +0.3 [−1.0, +1.7] | +2.8 [+1.5, +4.1] | +3.1 [+1.5, +4.8] |
| G-anchor − start | +1.0 [+0.0, +1.9] | +4.0 [+3.1, +4.9] | −8.1 [−10.5, −6.0] | +0.8 [−0.8, +2.3] | +3.7 [+2.3, +5.3] | +4.5 [+2.9, +6.3] |
| G-dyn − G-uni | −0.1 [−0.8, +0.6] | −1.2 [−2.0, −0.5] | +3.3 [+1.9, +4.9] | +0.3 [−0.7, +1.4] | −0.8 [−2.0, +0.3] | −1.3 [−2.7, −0.1] |
| G-anchor − G-uni | +0.0 [−0.3, +0.4] | +0.1 [−0.3, +0.4] | −0.1 [−1.1, +0.7] | +0.8 [+0.2, +1.4] | +0.1 [−0.5, +0.8] | +0.1 [+0.0, +0.4] |
| G-uni − S-ctrl | +11.3 [+8.8, +13.9] | −0.1 [−2.1, +1.9] | +45.5 [+40.3, +50.7] | +9.6 | −2.3 [−5.5, +0.9] | −2.7 [−6.9, +1.6] |
| G-anchor − S-conv | +8.0 [+5.1, +11.0] | −6.7 [−8.9, −4.6] | +51.9 | +5.9 | −7.9 | −10.0 |

**Reading:**
- **GRPO moves the S-HN start back along the call / no-call trade-off,** recovering tool-item accuracy to the S-ctrl level (−0.1 pp) while keeping most of S-HN's NO_CALL gain (65% vs 20%).
- **Selection is not better.** On tool items where both models call a tool, accuracy changes by +0.1 to +0.3 pp (post-hoc; [PT_N4_learning_signal_analysis.md](PT_N4_learning_signal_analysis.md)).
- **No difficulty-aware variant beats uniform GRPO.**

## Kimi gap on identical earlier items

| Benchmark | Best 1.5B | Best GRPO | Kimi | Gap (best 1.5B) |
|---|---:|---:|---:|---:|
| Paper 1 confirm hard | S-conv 77.7 | G-uni / G-anchor 55.0 | 90.7 | −13.0 (not narrowed) |
| Baseline scale K = 100 | S-conv 71.7 | G-anchor 71.3 | 82.3 | −10.6 (not narrowed) |

## Compute

**SFT arms:** about 0.39 GPU-h each (1,087–1,428 s).

**GRPO arms:** 0.50 GPU-h each (30-minute limit). Rollouts generated:

| Arm | Rollouts |
|---|---:|
| uni | 4,736 |
| dyn | 7,552 |
| anchor | 4,736 |

**Shared-service downtime:**

| Window | Downtime |
|---|---:|
| n4 | 5,729 s |
| n4g | 6,829 s |

**Accuracy per GPU time:**
- S-HN reaches 71.5–71.9 on the N2 eval after 0.4 GPU-h.
- GRPO adds 0.9–1.0 pp overall. The selected checkpoints were reached after about 10 GPU-min (uni / anchor, step 25) and about 26 GPU-min (dyn, step 50) of each arm's 0.5 GPU-h budget.
