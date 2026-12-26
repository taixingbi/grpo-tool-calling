# Paper 1 — N9-E: technical feasibility

**Decision:** D-092.

**Status:** CPU checks pass. Two further checks are **in-window gates** that run before any training (below).

## Unit tests: `tests/test_pt_n9.py`, 13 passed

The tests run in a CPU environment with transformers 4.57.6 and peft 0.17.1, the node's pinned versions, and torch 2.16. The main suite (`.venv`, no torch) skips this file; there, 222 passed and 6 were skipped, the extra skip being this module.

| Check | Test | Result |
|---|---|---|
| Packed scores = K separate forwards (with padding, two rows of different length) | `test_packed_equals_naive_with_padding[sdpa, eager]` | max \|Δ\| < 1e-4 (tiny random Qwen2, fp32) |
| Multi-token names, prefix-sharing names (`[40, 41, 3]` vs `[40, 41, 42, 3]` vs `[40, 3]`) | the same + `test_candidate_order_invariance_and_multi_token` | exact |
| Candidate-order invariance of packing | `test_candidate_order_invariance_and_multi_token` | scores permute with the order |
| Gradient flow through packed scores (finite, non-zero) | `test_gradient_flows_through_packed_scores` | pass |
| Loss value, gradient direction (gold ↓, negatives ↑), shift invariance (Σ grad = 0), stability at scores −1e4 with τ = 0.1, subset indexing | `test_softmax_ce_values_direction_and_stability` | pass |
| Pairwise logistic = two-way InfoNCE | `test_pairwise_logistic_is_two_way_infonce` | pass |
| E3 at τ = 1 ≡ (1 + λ)-weighted SFT when the candidates hold the mass; exact gradient difference λ (p − q_C) | `test_listwise_tau1_is_weighted_sft_when_candidates_hold_the_mass` | pass |
| Subset InfoNCE ≠ weighted SFT (hard-negative push ratio > 2×) | `test_infonce_subset_differs_from_weighted_sft` | pass |
| The SFT term equals HF's causal-LM loss under every packing mode; aux / weight affect tool rows only; NO_CALL rows have no aux term | `test_sft_term_matches_standard_causal_lm_loss` | pass |
| Duplicate candidates: dedupe keeps the gold | `test_dedupe_keeps_gold` | pass |
| Data rows: terminator on every completion, unique candidates, negatives exclude the gold, K = number of candidates | `test_n9_data_rows_if_present` | pass (5 K = 5 high rows have no negatives: all their distractors are possibly-equivalent NDs, so no aux term) |
| The real trainer (HF `Trainer` 4.57.6, PEFT LoRA): 2 steps for every arm config, finite loss, reproducible under the same seed, E1 ≠ E1w ≠ E2 | `test_trainer_cpu_dry_run_all_arms` | pass |
| Selection uses dev only; request-clustered bootstrap | `test_analysis_select_and_registered_logic_on_synthetic_outputs` | pass |

**End-to-end smoke test of the registered analysis.** `pt_n9_analyze.analyze()` was run on synthetic outputs (real item ids, random outcomes; scratch directory, nothing committed). It runs every criterion, the sensitivities and the decision logic. Two bugs were found and fixed: numpy bools broke JSON serialisation, and the output path was hard-wired.

## Unconstrained scores (the N7-B lesson)

- **Lesson:** vLLM returns log-probs **after** the structured-output constraint, so they are not confidence scores. They are not reused anywhere in N9.
- **Training and pairwise evaluation:** both use teacher-forced log-likelihoods from the HF model (`pt_n9_losses`, `pt_n9_score.py`): unconstrained and full-sequence.
- **Rejected: vLLM `prompt_logprobs` with echo.** It is unconstrained, but it needs K full-prompt requests per item, and echo bypasses the prefix cache.
- **Ablation only: first-token logits (FIRST-style).** They are cheaper, but ambiguous for names that share a first token.
- **Forced-choice accuracy:** kept on vLLM structured choice, for continuity with N7-B. The teacher-forced score-argmax is reported alongside it as a constraint-free estimator.

## Efficient scoring

One packed forward per example over the prompt plus all scored continuations, with a 4D mask and position ids restarting after the prompt. At K = 100 that is +430 tokens on a ~2,050-token prompt (+21%), instead of 100 separate full-context passes (~100×).

**Training token budgets** (from `pt_n9_inputs.json`):

| Arm | Packing | Tokens |
|---|---|---:|
| E1 / E1w | gold only | 2.62 M |
| E2 | gold + ≤ 8 negatives | +2.6% |
| E3 | all K | +9.6% |

## Memory and runtime estimates for the longest prompts

**Reference:** N3 S-HN SFT on the same GPU type (RTX 3090, 24 GB) took 5.71 s/step and peaked at 23.3 GB. It used HF `Trainer` with full-vocabulary fp32 logits, batch 2 × up to 2,434 tokens. The logits alone account for about 7 GB (bf16 + fp32 upcast + gradient over 2 × 2,434 × 151,936).

**N9 trainer at the worst case** (batch 2 × 2,711 tokens, every K = 100 candidate packed):

| Component | Estimate |
|---|---|
| Weights | ≈ 3.1 GB bf16 |
| LoRA parameters and Adam state | ≈ 0.25 GB |
| Checkpointed activations | ≈ 0.5 GB |
| Recomputed layer (MLP 8,960 wide) | ≈ 0.4 GB |
| Mask | ≈ 0.05 GB |
| Chunked logits (256 positions × V, fp32, with recompute) | ≈ 0.5 GB |

- **Estimate:** 6–10 GB allocated, with headroom for SDPA workspace and fragmentation.
- **Preflight limit:** 21 GB reserved.
- **Fallback:** micro-batch 1 × 16. The objective is unchanged, because the loss is normalised by the effective batch's supervised tokens.

**Runtime, scaled from N3 and to be confirmed by the preflight:**

| Arm | s/step | Time for 250 steps |
|---|---:|---:|
| E1 / E1w | 5.0–6.0 | 21–25 min |
| E2 | — | 22–26 min |
| E3 | — | 24–29 min |

The masked SDPA kernel is slower than the causal fast path, which offsets part of the saving from not computing full logits. This is an estimate, not a measurement.

**Evaluation scoring (`pt_n9_score.py`, no gradient, bf16).**
- Per model: about 3.4 M tokens, for diag K = 50 / 100 at low and high density (1,584 items) plus dev high density (300 items).
- At about 15k tokens/s that is about 4 min per model, including loading.

## In-window gates (before any training; a failure aborts the window and the EXIT trap restores the 7B service)

1. **`pt_n9_pack_check.py`.** On the **real** base model in bf16, the 3 longest N9-dev K = 100 items are scored packed and as 100 separate forwards each. The window stops if the maximum absolute difference exceeds 0.05 nats or the argmax differs.
2. **`pt_n9_preflight.sh`.** One full optimisation step on the 16 longest K = 100 rows with every candidate packed (E3, the worst case). It tries batch 2, then 1, against the 21 GB limit, and writes `window/n9_batch.txt`.
3. **Time gates.** E1w, E2 and E3 each start only if E1's measured `train_s` (+10 / 15 / 30% and 2 min) fits before the watchdog. Otherwise the plan stops and the service is restored.

## Known technical risks

- **Mask handling.** The 4D custom mask path depends on transformers' handling of 4D masks. It is verified on 4.57.6 on CPU. On GPU, SDPA's handling of a 4D float mask in bf16 is covered by gate 1.
- **Mask construction on the CPU.** The collator builds an O(T²) boolean mask per row, about 7 M entries at T = 2,711. This is negligible next to a GPU step but adds to the data loader; `dataloader_num_workers = 0`, as N3.
- **Eval tooling.** `prediction_step` returns the loss only, so the validation set is a loss monitor and selection uses N9-dev forced choice.
