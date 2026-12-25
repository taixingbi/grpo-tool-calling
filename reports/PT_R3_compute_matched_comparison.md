# Paper 1 — PT-R3: compute- and exposure-matched SFT vs GRPO

**Decision:** D-078 / D-079.

**Status:** **measured** (window R1), Qwen2.5-1.5B only.

**Data:**
- `results/PT_replication_comparison.json` (`training_compute`, confirm / test comparisons);
- the dev curves in `results/pt_runs/r1/dev_curves.json`;
- figures `reports/figures/pt_r_dev_*_vs_*.svg`.

**Main question:** can GRPO match SFT at a comparable computational cost?

## 1. What each method costs (measured on one RTX 3090; wall-clock excludes model loading and evaluation)

| Run | Optimizer steps | Examples / prompts | Rollouts | Tokens processed | Train wall | GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| SFT (8,000 rows, 1 epoch) | 500 | 8,000 examples | — | 3.01 M (30.6 k supervised) | 1,253 s | 0.348 |
| SFT-P1200 (GRPO prompts of steps 1–150) | 75 | 1,200 | — | 0.46 M | 230 s | 0.064 |
| SFT-P2400 (GRPO prompts of steps 1–300) | 150 | 2,400 | — | 0.91 M | 407 s | 0.113 |
| GRPO-C, 100 steps | 100 | 800 prompts | 6,400 | ≈ 2.44 M per pass | ≈ 1,465 s | 0.407 |
| GRPO-C, 150 steps | 150 | 1,200 prompts | 9,600 | ≈ 3.66 M per pass; 37.8 k generated | 2,181 s | 0.606 |
| GRPO-C, 300 steps | 300 | 2,400 prompts | 19,200 | ≈ 7.31 M per pass; 75.9 k generated | 4,361 s | 1.211 |

**GRPO step time:**
- **Breakdown:** rollout generation (HF `generate`, 64 rollouts per step) 22%, reference forward pass 12%, policy forward / backward 66%.
- **Passes:** every rollout sequence is processed three times (generation, reference, policy).
- **Equal steps ≠ equal compute:** one GRPO step costs **5.8×** an SFT step (14.5 s vs 2.5 s).

## 2. Pre-registered comparisons on `confirm` (seed-averaged; Holm family Q1–Q5)

| Comparison | GPU-h (SFT : GRPO) | Prompts seen (SFT : GRPO) | Δ joint (pp) | 95% CI | Holm p | Verdict |
|---|---|---|---:|---|---:|---|
| **Q4 compute-matched:** SFT 500 steps vs GRPO-C 100 steps (3 seeds each) | 0.348 : 0.407 (**GRPO gets 17% more**) | 8,000 : 800 | **+3.12** | [+2.16, +4.13] | 0.0003 | **PASS**; all 3 same-seed pairs > 0 |
| **Q5 exposure-matched:** SFT-P1200 vs GRPO-C 150 steps, seed 42 (**identical 1,200 prompts**) | 0.064 : 0.606 (GRPO gets 9.5× more) | 1,200 : 1,200 | +0.72 | [−0.29, +1.73] | 0.23 | **inconclusive** (not significant; not an equivalence claim) |

**Descriptive (one seed, no test):**

| Comparison | GPU-h (SFT : GRPO) | Confirm | Test |
|---|---|---|---|
| SFT-P2400 vs GRPO-C 300 steps, same 2,400 prompts | 0.113 : 1.211 | 96.8 vs 95.5 | 93.4 vs 92.3 |
| SFT-P1200 vs GRPO-C 150 steps | 0.064 : 0.606 | 95.4 vs 94.7 | 92.1 vs 91.1 (+1.0 [−0.1, +2.2]) |

**On the opened test (replication):** compute-matched SFT-500 − GRPO-100 = +3.80 pp [+2.80, +4.82].

## 3. Learning curves on dev (selection data; every checkpoint, every seed)

Dev joint accuracy on the primary composite (620 items):

| Budget | SFT (seeds 42 / 43 / 44) | GRPO from base (seeds 42 / 43 / 44) |
|---|---|---|
| ≈ 0.09 GPU-h | **93.6 / 92.4 / 93.3** (125 steps) | — |
| ≈ 0.20 GPU-h | 93.7 / 94.2 / 93.7 (250 steps, 0.17 h) | 88.5 / 88.9 / 87.0 (50 steps) |
| ≈ 0.35–0.41 GPU-h | **94.9 / 94.2 / 94.8** (500 steps) | 89.9 / 90.7 / 89.9 (100 steps) |
| 0.61 GPU-h | — | 90.2 / 90.7 / 90.7 (150 steps) |
| 1.21 GPU-h | — | 91.7 (300 steps, seed 42) |

**Frozen base:** 83.9.

- **SFT after 5 GPU-minutes** (125 steps) beats GRPO after 73 GPU-minutes (300 steps) on dev.
- **The same ordering holds for NO_CALL, correct-tool and unseen-tool accuracy** against GPU hours (`pt_r_dev_no_call_vs_gpu_hours.svg`, `pt_r_dev_tool_vs_gpu_hours.svg`, `pt_r_dev_unseen_vs_gpu_hours.svg`).
- **The same holds against optimizer steps and tokens** (`pt_r_dev_acc_vs_steps.svg`, `pt_r_dev_acc_vs_tokens.svg`).

## 4. By track at the frozen budgets (confirm, 3-seed means; SFT − GRPO in pp, 95% CI)

| Track | SFT | GRPO | Δ |
|---|---:|---:|---|
| NO_CALL | 96.1* | 91.9* | +4.1 [+2.4, +6.0] (n = 400) |
| Seen tools | 98.8 | 96.2 | +2.7 [+1.2, +4.4] |
| Unseen tools | 97.3 | 95.2 | +2.1 [+0.6, +3.7] |
| Unseen families | 85.6 | 83.3 | +2.3 [−1.9, +6.8] (n = 88) |
| Hard (provisional) | 76.8 | 63.6 | **+13.2** [+9.4, +17.2] |

\* NO_CALL here is the primary-composite NO_CALL accuracy (nocall track + family NO_CALL items).

## 5. Answer

**At comparable or larger GPU budgets, this GRPO recipe does not match SFT.**
- **Matched compute (Q4):** GRPO gets slightly more GPU time and is 3.1 pp worse; every seed agrees.
- **Equal prompt exposure (Q5):** the gap shrinks to +0.7 pp and is not significant, but SFT reaches that level with **9.5× less GPU time**.

**The SFT advantage therefore decomposes into two parts:**
1. **Data exposure:** SFT's frozen budget covers 8,000 labelled examples vs GRPO's 1,200 prompts. At equal prompts the accuracy difference is small (and statistically unresolved).
2. **Compute efficiency:** a supervised label costs one forward / backward pass; a GRPO prompt costs 8 sampled rollouts plus reference and policy passes, and most groups carry no signal (PT-R6).

**Limitations:**
- one GRPO recipe;
- HF `generate` rollouts (a faster rollout engine would reduce GRPO cost by at most the 22% rollout share);
- one seed for the exposure-matched arms;
- SFT GPU time per checkpoint is interpolated linearly.
