# Paper 1 — N9-C: training methodology (E0–E3)

**Decision:** D-092.

**Status:** prepared, CPU-verified, **not run**.

**Code:**
- trainer: [pt_n9_train.py](../paper1-post-training/train/pt_n9_train.py) (HF `Trainer` subclass; the same optimiser, scheduler, LoRA and checkpointing as `src/training/sft_train.py`);
- losses and scoring: [pt_n9_losses.py](../paper1-post-training/train/pt_n9_losses.py);
- configs: `paper1-post-training/configs/pt_n9_{e1,e1w,e2,e3}.yaml`.

## Shared setup (all trained arms)

- **Model:** Qwen2.5-1.5B-Instruct @ 989aa79, with LoRA r16 / α 32 / dropout 0.05 on all linear projections.
- **Optimisation:** lr 1e-4 cosine, warmup 3%, effective batch 16 (2 × 8; fallback 1 × 16, chosen by the preflight and then used by every arm), 250 steps (one epoch over the 4,000 N9 rows), seed 42, bf16, gradient checkpointing. These are the N3 (`pt_n3_sft.yaml`) settings.
- **Data:** the same `n9_train.inputs.jsonl.gz` in the same seeded order for every arm. That fixes the requests, labels, candidate lists, near-duplicate (ND) exposure and NO_CALL rows. Arms differ **only** in the `n9` config block.
- **Checkpoints:** saved at steps 62, 124, 186, 248 (and 250); the dev evaluation uses 124, 186 and 248 (as N3).

## Arms

| Arm | `n9` block | Objective (per effective batch; N_tok = supervised gold tokens) |
|---|---|---|
| **E0** | — | Historical original SFT (`ckpt/pt/sft/selected`, PT data). A reference only, not data-matched. |
| **E1** | pack gold, no aux | L = Σ_tok nll / N_tok: plain SFT on N9 (**primary control**) |
| **E1w** | pack gold, `tool_weight 2` | L = (Σ_tool tok 2 · nll + Σ_NO_CALL tok nll) / N_tok: name-weighted SFT, w = 1 + λ |
| **E2** | pack negs, softmax, λ 1, τ 1 | L_E1 + λ · Σ_tool ex CE_τ(gold ∣ {gold} ∪ H_ex) / N_tok, where H_ex is ≤ 8 loss negatives (mined functional NDs, highest cosine first) |
| **E3** | pack all, softmax, λ 1, τ 0.5 | L_E1 + λ · Σ_tool ex CE_τ(gold ∣ all K candidates) / N_tok |

The values (λ = 1, τ_E2 = 1, τ_E3 = 0.5, w = 2) were **fixed before any N9 training**. The pilot does no tuning; dev is used for checkpoint selection only.

## Definitions

**Candidate score (positive and negative representations).**
- s_c = Σ_t log p(y_c,t ∣ prompt, y_c,<t) over the completion `"<name><|im_end|>"`.
- This is exactly the SFT target format, so the SFT loss of the gold is −s_gold.
- The terminator separates names that share a prefix (`get_user` vs `get_user_info`). This is likely why one N7-B item gave an invalid forced output; here the terminator removes the problem.
- Scores are teacher-forced and **unconstrained** (no vLLM constrained decoding).

**Multi-token names and length normalisation.**
- Scores are **summed, not length-normalised**: summed log-probability is what greedy decoding ranks and what SFT optimises.
- Names average 4.3 tokens including the terminator. Length normalisation would be a separate ablation; it is not in the pilot.

**Softmax CE with temperature.**
- CE_τ(g ∣ S) = τ · [−s_g / τ + logsumexp_{c ∈ S} (s_c / τ)].
- The τ factor keeps the gradient scale comparable across τ.
- It is shift-invariant: moving probability mass from every candidate to NO_CALL or to non-candidate strings leaves it unchanged (unit test). The aux term therefore has no first-order effect on call propensity.

**Multiple negatives.** All negatives enter one softmax (InfoNCE / ListNet top-1), not a sum of pairwise terms. The pairwise logistic loss is the one-negative special case (unit test: identical to two-way InfoNCE).

**Hard-negative selection (E2).**
- Static, fixed by the dataset: ND distractors with a functional relation tag, highest cosine to the gold first, up to 8.
- Filled with the highest-cosine other distractors.
- **Never** an `unclassified` (possibly equivalent) ND.
- Overall, 51% of loss negatives are true NDs. In low-density items they are necessarily the most similar random fillers.

**Duplicates.** Candidate completions are unique within every item (asserted). `dedupe()` keeps the gold if duplicates ever occur (unit test).

**NO_CALL examples.** SFT term only, weight 1 in every arm. No aux term, so the NO_CALL component is identical across arms in data and in objective.

**Normalisation.** The aux term is in per-token units: it is divided by the same N_tok as the SFT term. With this choice, E3 at τ = 1 equals E1w exactly in the regime below.

**Invalid outputs.** Not applicable in training: the score is defined for every candidate. In evaluation, forced choice (vLLM structured choice) and score-argmax (teacher-forced) always return a candidate; constrained-decoding failures are counted wrong, as in N7-B.

## Are E2 and E3 genuinely different? Verified, then partly consolidated

1. **E3 at τ = 1 is name-weighted SFT.**
   - L_SFT + λ · CE_1(g ∣ C) = (1 + λ) L_SFT + λ log Σ_{c ∈ C} p(c).
   - For one-token names the gradient difference from (1 + λ)-weighted SFT is exactly λ (p − q_C). Here q_C is p renormalised on C. The difference vanishes when the candidate names hold the probability mass, which is the regime of a trained SFT model.
   - Verified numerically: `test_listwise_tau1_is_weighted_sft_when_candidates_hold_the_mass`.
   - **Consolidation:** the τ = 1 listwise arm is the E1w control. It is not run as a separate method.
2. **E2 (subset normaliser) is not a reweighting of SFT.**
   - Restricting the normaliser to {gold} ∪ H renormalises over a few mined negatives.
   - Relative to an easy negative, the hard negative is pushed down far harder than under weighted SFT (unit test `test_infonce_subset_differs_from_weighted_sft`: ratio > 2×).
   - On confident items (q_g ≈ 1) the aux gradient vanishes, unlike E1w.
3. **E3 at τ = 0.5 vs E2.** These are the same family (candidate-normalised softmax CE on sequence scores) and differ only in:
   - **the normalisation set:** embedding-mined, rule-filtered (E2) vs all K, with model-mined hardness through τ (E3);
   - **the temperature.**
   - They converge if the model's top confusers are in H and τ → 0.
   - **They are registered as two variants of one family:**
     - **E2** is the primary treatment.
     - **E3** is exploratory, under the revised-budget Plan B.
     - The "E3 restricted to H" bridge and "E2 with random negatives" are follow-ups, not pilot arms.

## Computational complexity

**Packing.**
- Each training row is one sequence: [prompt][cand_1]…[cand_M].
- Candidate tokens get position ids L + i.
- A 4D additive mask lets each candidate attend to the prompt and to its own earlier tokens only.
- Cost: one forward/backward over L + Σ|y_c| tokens, instead of M separate full-context passes.
- Verified: packed scores equal separate forwards (maximum difference < 1e-4) under transformers 4.57.6 (the node's version), for both SDPA and eager attention, with padding, prefix-sharing names and permuted candidate order.

**Logits.** Computed only at gold and candidate positions: chunked (256) and checkpointed log-softmax, never [B, T, V]. N3 materialised full-vocabulary fp32 logits for every position.

**Forward tokens, from the tokenised data.**

| Arm | Tokens | vs E1 |
|---|---:|---:|
| E1 / E1w | 2.62 M | 1 |
| E2 | — | +2.6% |
| E3 | — | +9.6% |

- Longest packed sequence: 2,711 (all K = 100 candidates); longest SFT sequence: 2,361.
- At K = 100 the 100 candidate continuations add about 430 tokens to a 2,050-token prompt. The alternative, 100 separate forwards, would cost about 100× the prompt.
- Memory for the [B, T, T] mask is negligible (about 44 MB at T = 2,711, B = 2). Attention with an explicit mask uses SDPA's memory-efficient kernel, not the causal fast path; the wall-time cost of that is measured by the preflight.
