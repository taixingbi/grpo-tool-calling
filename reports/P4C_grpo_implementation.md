# P4-C · Multi-turn, execution-grounded GRPO: implementation and verification

**Summary.**
- **A custom trainer** (`src/training/grpo_train.py`, `src/training/grpo/`) implements genuine multi-turn GRPO with LoRA on gpu-node-1.
  - **Each rollout:** receives the task and the 15 tool definitions; samples an assistant turn; any tool call runs in that rollout's own environment, and the real observation is appended; it continues until it answers or hits a budget.
  - **Reward:** R3 on the validated execution outcome.
- **Unit tests** (10, on the node CPU with the training library versions; 5 of them also locally) check every property the brief lists, before any GPU training.
- **One numerical issue** surfaced in the smoke and was fixed before the pilot: noisy old-policy log-probs from a separate bf16 pass (D-046).

## Algorithm (per optimizer step)

1. **Tasks:** `tasks_per_step` = 4 training tasks are drawn from the curriculum schedule, × G = 8 rollouts = 32 episodes.
2. **Rollouts:**
   - **Generation:** all unfinished episodes advance one assistant turn per round, with batched HF `generate` (T = 1.0, top_p = 1, top_k off, repetition penalty 1, ≤ 384 new tokens, stop at `<|im_end|>`).
   - **Execution:** calls are parsed (lenient parser) and executed in the episode's own `ToolEnv`. Malformed blocks are recorded as `MALFORMED_TOOL_CALL`, never executed. Observations are appended as the exact template text for `tool` messages.
3. **Reward:** R3 from the validator record and trace. Advantage = reward − group mean (D-044).
4. **Reference log-probs:** with the LoRA adapter disabled, i.e. the starting checkpoint (Base, E2, or E2 + Execution-SFT), no grad.
5. **Update:** loss = −Σ_policy tokens [min(r·A, clip(r, 0.8, 1.2)·A) − β·k3-KL] / N_policy tokens in the batch, with β = 0.04. Then gradient clipping at 1.0 and AdamW (LoRA r = 16, α = 32, dropout 0, all linear projections, gradient checkpointing).
6. **Checkpoints and logs:** the adapter is saved every 10 steps; per-step metrics go to `train_log.jsonl` and per-episode outcomes to `episodes.jsonl`.

## Verification (`tests/test_grpo.py`)

| Brief requirement | How it is guaranteed | Test |
|---|---|---|
| Independent environment state per rollout | `EpisodeBuilder.start` constructs a new `ToolEnv` per episode; the environment's own isolation gates (G5) apply | `test_each_rollout_has_its_own_environment` (distinct envs; the scripted transient failure hits every episode's first call independently) |
| Correct assistant-token loss masking | `mask` is 1 exactly on sampled ids, appended verbatim (never re-tokenized); 0 on system, tools, user, tool responses and template separators | `test_tokens_equal_template_and_mask_only_policy`: decoded ids equal the chat-template render; re-tokenizing reproduces the ids; masked text contains no `<tool_response>`, `<|im_start|>` or tool schema; one sampled `<|im_end|>` per turn |
| Tool-response tokens excluded from policy loss | log-probs are computed only at positions predicting mask = 1 tokens | `test_no_gradient_from_tool_or_prompt_tokens`: ∂loss/∂logits is non-zero exactly at those positions and zero everywhere else, tool-response positions included |
| Selective log-probs are correct | hidden state at t−1 → `lm_head` → log-softmax at token t | `test_selective_logprobs_match_full_forward` (equal to a full forward, 1e-4) |
| Correct old-policy log-probs | single pass per batch: `lp_old` = detached training forward (D-046); a separate no-grad pass is logged as a diagnostic | `test_ratio_one_on_policy_and_clipping_and_kl`; end-to-end test asserts the no-grad pass equals the policy before the update (fp32 CPU, < 1e-4) |
| Clipping and KL | clipped surrogate and k3 KL | the same test: ratio 1 → no clipping, KL 0; ratio e with A > 0 → clipped at 1.2; with A < 0 → pessimistic branch |
| Reference model | adapter disabled = starting checkpoint | `test_reference_is_adapter_disabled` (differs from the adapted policy; repeated passes deterministic) |
| Correct group-relative advantages | mean-centred per group of G | `test_group_advantages_and_zero_variance` (mean zero, ordering kept, zero-variance group → zero advantage) |
| Correct episode termination | final answer (no `<tool_call>` block), max turns (8), tool-call budget (10), context limit (12,000 tokens) | `test_truncation_and_limits` |
| Correct handling of truncation | a turn without an end-of-turn token within 384 tokens ends the episode with reason `truncated`; its tokens stay in the loss with the failing reward | `test_truncation_and_limits` |
| No gradient from tool-generated tokens | as above; tool observations never carry mask = 1 | `test_no_gradient_from_tool_or_prompt_tokens`, `test_malformed_call_recorded_not_executed` |
| Multi-turn, not single-turn text | the trainer only consumes `run_rollouts` episodes; the oracle-replay tests run 2–5 tool rounds per episode | all of the above; `test_cpu_end_to_end_two_steps` runs the real entry point (tiny model, 2 steps, checkpoint saved) |

## Numerical finding in the smoke (D-046)

- **The issue:** with bf16 on the GPU, the separate no-grad pass and the training forward (with grad and gradient checkpointing) give per-token log-probs that differ by up to 0.25–0.45 nats. This is the maximum over about 2–4k policy tokens per step. Different attention kernel paths are used with and without grad. The mean effect was small (clip fraction ≤ 0.22%).
- **Why it matters:** it made the importance ratio noisy even though the update is on-policy.
- **The fix:** the loss uses the training forward, detached, as `lp_old` (ratio exactly 1); the separate pass is logged (max and mean deviation) as a diagnostic.
- **What remains:** the reference pass carries the same numerical noise, so the measured KL (≈ 2–7e-4 per token at initialization) is a noise floor, not policy drift.

## Smoke measurements (5 steps, window 2)

| | Arm C (Base) | Arm D (E2) |
|---|---|---|
| Step time | 120–144 s | 87–128 s |
| … rollout / reference / update | 54–76 / 17 / 49–53 s | 22–59 / 17 / 48–51 s |
| Policy tokens per step (32 episodes) | 2.5–3.9 k | 1.5–2.1 k |
| Longest episode | 4,549 tokens | 4,487 tokens |
| Peak GPU memory reserved | 22.2 GB | 21.3 GB |
| Gradient norm | 0.10–0.18 | 0.13–0.23 |
| Terminations | 160 final answers | 159 final answers, 1 truncated |

## Settings that differ from the brief's provisional values

| Setting | Brief | Used | Why |
|---|---|---|---|
| Learning rate | 5e-6 | **2e-5** | KL stayed at the numerical noise floor for 5 smoke steps; a LoRA would barely move in 40 steps (D-046) |
| Group size | 4 or 8 | 8 | halves zero-variance groups (P4-B) |
| LoRA dropout | (P2: 0.05) | 0 | train and eval forwards identical |
| Generation chunk | — | 16 | memory headroom (22.2 / 24 GB at 32) |

## Limitations

- **Sampler and trainer differ numerically:** HF generate with KV cache vs the training forward. The policy-gradient estimate is slightly off-policy at the level of that numerical noise.
- **Synchronous rounds:** each generation round waits for the slowest episode; there is no vLLM rollout engine. That is enough for 40-step pilots, not for large-scale training.
