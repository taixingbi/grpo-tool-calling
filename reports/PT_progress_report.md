# Paper 1 — progress report (session of 2026-12-25)

**Scope:** Tool Routing Post-Training with SFT and GRPO.

**Decisions:** D-072 (naming), D-073 (data and protocol), D-074 / D-075 (selections, window 2), D-076 (outcome).

**Status:**
- **Done:** the first complete experiment cycle (data → protocol → base → SFT → GRPO pilots → sealed test), run once.
- **Not done:** the paper is not complete. Seeds, longer GRPO, a human label audit and a second model family remain.

## 1. Repository

| Item | Status |
|---|---|
| Naming migration | Baseline (formerly Paper 1, complete), Paper 1 (formerly Paper 2, active), Paper 2 (formerly Paper 3, planned), Historical Agent Execution Research (archived) |
| Indexes | [REPOSITORY_INDEX.md](../REPOSITORY_INDEX.md), [MIGRATION_MAP.md](MIGRATION_MAP.md) |
| Moved files | none that hashes or decisions reference |
| Archived | the incomplete evidence draft, marked INCOMPLETE |

## 2. Data (PT-A)

Independent partition `pt_bench` v1 ([PT_dataset_audit.md](PT_dataset_audit.md)):

| Split | Items |
|---|---:|
| Train | 8,000 SFT + 3,000 GRPO |
| Dev | 837 |
| Test | 2,400: seen 500, unseen tools 600, NO_CALL 500, families 400, hard 400 |

- **Independence:** 0 template / exact / near-duplicate overlap with training or any Baseline file.
- **Exposed names:** the 11 reserved tool names exposed in the Baseline are excluded.
- **Name leakage:** 0 tool-name leakage.
- **Aliases:** 184 functional aliases are tagged.
- **Labels:** no human labels.

## 3. Results (test primary composite, 2,000 items)

| Method | Joint | NO_CALL | Tool accuracy | Unseen tools | Unseen families |
|---|---:|---:|---:|---:|---:|
| Base 1.5B | 85.5 | 71.1 | 92.9 | 92.0 | 69.5 |
| SFT | **95.2** | 90.8 | **97.5** | **97.7** | 81.2 |
| GRPO (150 steps) | 91.1 | 81.8 | 96.0 | 96.5 | 75.2 |
| SFT + GRPO | 95.1 | 91.4 | 97.0 | 96.8 | 81.8 |
| Frozen 7B reference | 93.6 | 89.8 | 95.7 | 95.8 | 79.7 |

| Criterion | Δ (pp) | 95% CI | Verdict |
|---|---:|---|---|
| S1 SFT | +9.75 | [+8.25, +11.25] | **PASS** |
| S2 GRPO | +5.65 | [+4.55, +6.75] | **PASS** |
| S3 SFT → GRPO | −0.15 | [−0.50, +0.15] | **FAIL** |
| S4 (unseen tools and families) | | | **PASS** for SFT and GRPO |

**Secondary arms:**
- GRPO for 300 steps: 92.3%.
- SFT → GRPO on a difficulty-filtered pool: 95.2%, identical to SFT.

Details: [PT_sft_results.md](PT_sft_results.md), [PT_grpo_results.md](PT_grpo_results.md), [PT_comparison.md](PT_comparison.md).

## 4. Compute

| Window | Contents | Downtime |
|---|---|---:|
| 1 | base eval, SFT, GRPO-C, GRPO-D, evaluations | **6,139 s** |
| 2 | difficulty filtering, D2, C-ext, evaluations | **4,724 s** |

**Training time:**

| Run | Wall time |
|---|---:|
| SFT | 1,253 s |
| GRPO-C | 2,188 + 2,174 s |
| GRPO-D | 2,162 s |
| GRPO-D2 | 2,205 s |

Total ≈ 2.8 GPU-hours of training on one RTX 3090. Peak memory 23.9 GB (SFT) / 22.2 GB (GRPO); temperature ≤ 77 °C.

**Window 3** (position robustness and latency, descriptive): **207 s** downtime.

**Secondary result:** SFT removes the base model's 21–23-pp last-position bias (gap −0.6 / −0.8 pp). GRPO reduces it to 5–6 pp. See [PT_comparison.md](PT_comparison.md) §5.

**Restores:** all verified (health 200, 7B listed, test inference answered). gpu-node-2 was never contacted.

**7B reference:** ran read-only on the shared service at 6 concurrent requests (≈ 12 min).

## 5. Open questions and next experiment

1. **Recommended next experiment:** **3 seeds each of SFT (arm B) and GRPO from base (arm C) at matched compute**, plus **a longer GRPO-from-base run** (for example 1,000 steps) on the same frozen partition and protocol. It would establish seed variance and whether GRPO alone can reach SFT.
2. **Why GRPO after SFT adds nothing:** run a human audit of SFT's residual errors (are they label noise or ambiguity?) and the stratified label audit.
3. **Position robustness:** measured for the trained arms in window 3. It remains open whether GRPO from base removes the bias with longer training.
4. **A second frozen model family** for generality.
