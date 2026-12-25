# Paper 1 — PT-R2: multi-seed Qwen2.5-1.5B replication

**Decision:** D-078 (protocol) / D-079 (outcome).

**Status:** **measured** (window R1).

**Data:** [`results/PT_replication_comparison.json`](../results/PT_replication_comparison.json) (aggregates only).

**Freeze:** `results/PT_R_freeze_r1.json` (13:10:13 UTC). It was written after all R1 selections and before any new confirm or test output was read. The analysis verifies every sealed sha256.

**Recipes:** the frozen `pt_sft.yaml` and `pt_grpo.yaml` were run unchanged; only `--seed` differs.
- **Seed 42** is the first-cycle run.
- **Seeds 43 and 44** are new.
- **Selection:** dev only, earliest checkpoint wins ties.
  - SFT: all three seeds selected step 500.
  - GRPO-C: all three seeds selected step 150.

## 1. Per-seed results (joint accuracy, primary composite)

| Arm | Seed | Dev (all 837) | **Confirm** (1,388, fresh, sealed) | Test (2,000, opened; replication) |
|---|---|---:|---:|---:|
| A base | — | 80.9 | 90.2 | 85.5 |
| B SFT | 42 | 93.0 | 97.7 | 95.2 |
| B SFT | 43 | 92.6 | 97.5 | 94.3 |
| B SFT | 44 | 92.7 | 96.7 | 94.6 |
| C GRPO from base | 42 | 88.1 | 94.7 | 91.1 |
| C GRPO from base | 43 | 88.7 | 94.8 | 91.9 |
| C GRPO from base | 44 | 87.6 | 93.8 | 91.5 |
| D SFT → GRPO | 42 | 93.3 | 97.3 | 95.1 |
| Frozen Qwen2.5-7B | — | 92.0 | 94.5 | 93.6 |

**Seed spread** (training-seed variation; the same evaluation items for every seed):

| Arm | Confirm: mean ± SD [min, max] | Test: mean ± SD [min, max] |
|---|---|---|
| SFT | **97.3 ± 0.5** [96.7, 97.7] | 94.7 ± 0.5 [94.3, 95.2] |
| GRPO from base | **94.4 ± 0.6** [93.8, 94.8] | 91.5 ± 0.4 [91.1, 91.9] |

- **Training-seed spread is small** (SD ≈ 0.5 pp) next to the arm differences (3–7 pp).
- **The two uncertainties are separate:** evaluation-sample uncertainty is in the CIs below, which are conditional on these seeds. The three seeds are **not** independent test sets.
- **Confirm is easier than test:** confirm accuracies are higher for every arm (base 90.2 vs 85.5). Confirm has fewer unseen-family items (88 vs 400), the hardest track, so only paired, same-split comparisons are meaningful.

## 2. Pre-registered confirmatory tests on `confirm`

**Method:** seed-averaged per-item correctness; paired bootstrap 95% CI; sign-flip permutation p; Holm over Q1–Q5.

| ID | Comparison | Δ (pp) | 95% CI | Holm p | Verdict |
|---|---|---:|---|---:|---|
| Q1 | SFT (3 seeds) − base | **+7.08** | [+5.69, +8.57] | 0.0003 | **PASS** |
| Q2 | GRPO-C (3 seeds) − base | **+4.23** | [+3.15, +5.36] | 0.0003 | **PASS** |
| Q3 | SFT (3 seeds) − GRPO-C (3 seeds) | **+2.86** | [+1.95, +3.79] | 0.0003 | **PASS** |
| Q4 | compute-matched (see PT-R3) | +3.12 | [+2.16, +4.13] | 0.0003 | **PASS** |
| Q5 | exposure-matched (see PT-R3) | +0.72 | [−0.29, +1.73] | 0.23 | **not significant (inconclusive)** |
| Q6 | equivalence: D − SFT (seed 42), margin ±1 pp | −0.43 | 90% CI [−0.79, −0.14] | — | **equivalent within ±1 pp** (TOST); the point estimate is slightly negative |

**Consistency across seeds** (each seed's own paired 95% CI on confirm):

| Comparison | Seed 42 | Seed 43 | Seed 44 | Every seed's CI excludes 0? |
|---|---|---|---|---|
| SFT − base | +7.5 [+6.1, +9.1] | +7.3 [+5.8, +8.8] | +6.5 [+5.0, +8.0] | yes |
| GRPO − base | +4.5 [+3.4, +5.6] | +4.6 [+3.5, +5.8] | +3.6 [+2.3, +4.8] | yes |
| SFT − GRPO (same seed) | +3.0 [+2.0, +4.1] | +2.7 [+1.7, +3.7] | +2.9 [+1.8, +4.0] | yes |

## 3. Replication on the opened test (descriptive)

| Comparison (3-seed means) | Δ (pp) | 95% CI | First cycle (seed 42, D-076) |
|---|---:|---|---:|
| SFT − base | +9.25 | [+7.82, +10.70] | +9.75 |
| GRPO − base | +6.05 | [+4.97, +7.15] | +5.65 |
| SFT − GRPO | +3.20 | [+2.28, +4.15] | +4.10 |
| D − SFT (seed 42) | −0.15 | [−0.50, +0.15] | −0.15 (S3 fail) |

**Regression check** (frozen seed-42 arms re-served in window R1 against the sealed first-cycle outputs, same items):

| Arm | Per-item agreement | Joint accuracy, re-served vs original |
|---|---:|---|
| Base | 99.5% | 85.3 vs 85.5 |
| SFT | 99.8% | 95.2 vs 95.2 |
| GRPO | 99.6% | 91.05 vs 91.1 |

Serving is reproducible up to vLLM batch non-determinism (≤ 0.5% of items flip).

## 4. Training stability and compute (RTX 3090, gpu-node-1)

| Run | Train wall | s / step | Peak reserved | Max GPU temperature | Instability |
|---|---:|---:|---:|---:|---|
| SFT seed 42 / 43 / 44 | 1,253 / 1,254 / 1,250 s | 2.50 | 23.2 / 22.7 / 23.1 GB | 73 °C | none (finite gradients; dev loss 0.078–0.085 at step 500) |
| GRPO-C seed 42 (150 steps) / 43 / 44 | 2,181 / 2,187 / 2,174 s | 14.5 | 22.8 / 22.2 / 22.1 GB | ≤ 77 °C | none: valid outputs ≥ 0.98; no NO_CALL or tool collapse; zero-variance groups 78–85% |

**This session's GPU use:**
- **Training:** 7,502 s (2.08 GPU-h).
- **Window R1:** 3.07 h of shared-service downtime (11,058 s), including about 23 minutes lost to a failed release signal (see PT_progress).

## 5. Answers

1. **SFT consistently outperforms the frozen base:** yes, in every seed, on confirm and test (+6.5 to +9.8 pp).
2. **GRPO from base consistently outperforms the frozen base:** yes, in every seed (+3.6 to +6.5 pp).
3. **SFT outperforms GRPO across seeds:** yes, in every seed pairing (+2.4 to +4.1 pp), at the frozen budgets.
4. **GRPO after SFT:** it adds nothing; it is equivalent to SFT within ±1 pp on confirm, with a point estimate of −0.4 pp. This is one seed for D.
5. **Frozen 7B (descriptive):** SFT (1.5B) exceeds it on confirm (97.3 vs 94.5) and on test.
