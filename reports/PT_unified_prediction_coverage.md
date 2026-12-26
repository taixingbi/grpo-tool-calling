# Paper 1 — Prediction coverage audit

**Decision:** D-093.

**Source files:**
- `paper1-post-training/benchmark/registry/predictions.json`: 389 prediction-file × dataset entries, from `results/pt_runs`, `results/paper1_runs` and the seven Kimi runs in `bedrock-runtime`;
- `results/UTRB_coverage.json`;
- full matrix: `paper1-post-training/benchmark/tables/coverage_matrix.md`.

## Reuse rule

A stored prediction is reused for a (model, benchmark, protocol) cell **only if all of the following match**, checked by `utrb_coverage.py` and enforced by `utrb_validate.py`:

| What must match | How it is checked |
|---|---|
| Request identity | item ids are unique across datasets; the script stops if one id has two contents |
| Candidate list, order and descriptions | the dataset file is byte-identical to the one evaluated: its sha256 is recorded in a freeze or manifest at run time; all 389 entries verify |
| Prompt | `cond`: R_name, or P1-B zero for the Baseline protocol |
| Output protocol | joint, forced or P1-B |
| Checkpoint | served alias → registry id → logged sha256 |
| Scoring rule | every stored outcome is re-scored by `utrb_validate.score`; all 19 primary files pass |

Predictions are never reused just because they came from a dataset with the same name.

## Primary benchmark UTRB-v1 (2,840 items; forced choice on 2,105 tool items)

| Model | Joint routing | Forced choice | Source |
|---|---|---|---|
| qwen15_base | COMPLETE | COMPLETE | n4 `final_eval.n3sft`; n7b `t1.n7sft` |
| sft_orig | COMPLETE | COMPLETE | n4 `final_eval.sftconv`; n7b `t1.sftconv` |
| grpo_orig | COMPLETE | **MISSING** | n4 `final_eval.grpoconv` |
| sft_ctrl, sft_hn, sft_cur | COMPLETE | COMPLETE | n4; n7b |
| sft_hn_merged, grpo_uni, grpo_dyn, grpo_anc | COMPLETE | COMPLETE | n4g; n7b |
| cal_sft_orig, cal_sft_hn, router_hn_anc, router_hn_sftorig | DERIVED on CPU (components complete; N2-dev thresholds) | derived | this audit |
| bm25, keyword | **run on CPU in this phase** (threshold tuned on N2 dev) | argmax score | this audit |
| bge_m3, supervised_lr_emb, p1e_hybrid | MISSING (CPU-runnable; needs bge-m3 request embeddings, plus 1.5B / 7B fallback for the hybrid) | — | — |
| qwen7b_base | **MISSING** | **MISSING** | — |
| sft_orig_s43 / _s44, grpo_orig_s43 / _s44 | **MISSING** | **MISSING** | — |
| sft_then_grpo, grpo_filtered, grpo_extended | **MISSING** | **MISSING** | — |
| kimi_k31 | **MISSING** | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) | — |
| n9_e1, e1w, e2, e3 | NOT TRAINED | NOT TRAINED | — |

No primary cell is classified TRAINING CONTAMINATION at request level, because UTRB-v1 excludes every overlapping request. The held-out-family *column* is contaminated for PT-era models and is marked † in the table.

## Legacy benchmarks (identical items within each; existing matched Kimi evaluations)

| Benchmark | COMPLETE (joint, R_name) | Partial | Missing |
|---|---|---|---|
| PT-R1 confirm (1,688) | base, original SFT ×3 seeds, GRPO ×3 seeds, SFT → GRPO, filtered GRPO, extended GRPO, **7B**, **Kimi** (Kimi run 20261225T174347Z, $5.31) | N2-phase arms: 300 (hard track) | — |
| Scale set (1,500 = Baseline scale track) | base, original SFT ×3, GRPO ×3, SFT → GRPO, **7B**, **Kimi** (20261225T180404Z, $9.59) | N2-phase arms: 600 (K = 50 / 100) | filtered / extended GRPO |
| PT test (2,400) | base, original SFT ×3, GRPO ×3, SFT → GRPO, filtered, extended, 7B | — | N2-phase arms, Kimi |
| Baseline confirm (5,600), P1-B protocol | BM25, bge-m3, supervised LR, 7B, Kimi (20261225T132948Z, $25.10) | base 600 | the Paper 1 R_name models: INCOMPATIBLE PROTOCOL |

**Kimi audit:**
- **Reusable:** the PT-R1 and scale runs used the R_name prompt and parser, and the dataset sha256 recorded in their manifests matches the current files. **They are reusable on exactly those items and must not be repeated.**
- **Not reusable for Paper 1 comparisons:** the Baseline-confirm run used the P1-B prompt (Tool IDs), so it is incompatible with the Paper 1 R_name protocol.
- **Probes:** the two dev probes are small (40 / 14 items).

## New inference actually required for a complete primary table

| Item | Requests | Where |
|---|---:|---|
| 7 PT-era checkpoints (SFT s43 / s44, GRPO s43 / s44, SFT → GRPO, filtered, extended): joint (3,000) + forced (2,250) on the N2 eval file | 36,750 | gpu-node-1, one window |
| Original GRPO, forced choice only | 2,250 | same window |
| Optional: N2-dev joint (960 each) for calibration of the 7 | 6,720 | same window |
| 7B base: joint + forced | 5,250 | shared 7B service (no downtime) |
| Kimi K3.1: joint only | 3,000 (or 2,840) | Bedrock (paid) |
| bge-m3 router, supervised LR, P1-E hybrid | CPU | workstation (bge-m3 weights needed) |

The full N2 eval file is evaluated so that rows stay identical in kind to the stored ones; the manifest selects the 2,840 UTRB-v1 items. Estimates are in [PT_unified_inference_plan.md](PT_unified_inference_plan.md).
