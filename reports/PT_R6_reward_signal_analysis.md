# Paper 1 — PT-R6: why GRPO after SFT adds little (reward-signal analysis)

**Decision:** D-078.

**Status:** **measured.** This is descriptive mechanism analysis: no gate, no selection. Only training prompts and dev items were used; no test or confirm item was involved.

**Data:**
- [`results/pt_runs/r1/reward_signal.json`](../results/pt_runs/r1/reward_signal.json) (aggregates; gitignored run directory; summarised in `results/PT_replication_comparison.json`);
- the script `paper1-post-training/eval/pt_r6_reward_signal.py`;
- probes from `pt_reward_probe.py` (window R1).

**Method:**
- For each probed checkpoint, every one of the 3,000 GRPO-pool prompts (and every dev item) gets **n = 8 samples at T = 1**, the GRPO rollout distribution, scored with the unchanged 0 / 1 reward.
- A group is:
  - **all-correct** if 8 / 8 samples are correct;
  - **all-wrong** if 0 / 8 are correct;
  - **mixed** otherwise.
- Only mixed groups have a non-zero GRPO advantage (advantage = reward − group mean).
- With 8 prompts per step, the expected number of informative groups per step is 8 × P(mixed).
- Training logs (`train_log.jsonl`) give the observed zero-variance share, KL, entropy and reward during training.

## 1. Reward-signal availability by checkpoint (GRPO training pool, 3,000 prompts)

| Checkpoint | All-correct | Mixed | All-wrong | Mean success | Informative groups / step |
|---|---:|---:|---:|---:|---:|
| Frozen base (start of GRPO-C) | 52.6% | **39.5%** | 7.9% | 77.3% | **3.16** |
| GRPO-C step 50 | 71.3% | 22.3% | 6.4% | 85.7% | 1.78 |
| GRPO-C step 150 (arm C) | 81.0% | 11.9% | 7.1% | 88.4% | 0.95 |
| GRPO-C step 300 (C-ext) | 86.6% | 7.6% | 5.7% | 91.4% | 0.61 |
| SFT seed 42, adapter (start of arm D) | 87.5% | 10.8% | **1.7%** | 94.8% | 0.86 |
| SFT seed 42, merged (served as the arm-D base) | 87.2% | 11.1% | 1.7% | 94.8% | 0.89 |
| GRPO-D step 50 (arm D) | 88.6% | 9.7% | 1.6% | 95.2% | 0.78 |
| GRPO-D2 step 50 (filtered pool) | 90.2% | 8.0% | 1.8% | 95.6% | 0.64 |

**By label (training pool), as all-correct / mixed / all-wrong:**

| Checkpoint | NO_CALL prompts | Tool prompts |
|---|---|---|
| base | 22.9 / **64.3** / 12.8% | 72.4 / 23.0 / 4.6% |
| GRPO-C 150 | 70.3 / 17.5 / **12.3%** | 88.2 / 8.2 / 3.7% |
| GRPO-C 300 | 80.4 / 10.9 / **8.7%** | 90.8 / 5.4 / 3.8% |
| SFT | 85.3 / 12.2 / **2.5%** | 89.0 / 9.8 / 1.2% |

**By training track (base → SFT, mixed share):**

| Track | Base | SFT |
|---|---:|---:|
| `nc_irrelevant` | 66.9% | 13.7% |
| `nc_removed` | 59.8% | 9.6% |
| `similar` | 27.8% | 13.6% |
| `std` | 21.4% | 8.6% |

**By candidate-set size K (5 / 10 / 15 / 20):** mixed shares are nearly flat for the base (39–40%) and for SFT (9–12%). Candidate-set size does not explain the signal shortage.

## 2. Observed during training (train logs, 10-step means)

| Run | Zero-variance groups (mean) | Informative groups / step | KL per token | Comment |
|---|---:|---:|---|---|
| GRPO-C seed 42 (steps 1–300) | 84.5% | 1.24 | 0.0006 → 0.02–0.06 | starts at 71% zero-variance and reaches 99% around step 250; the policy moves away from the base |
| GRPO-D (from SFT) | 88.4% | 0.93 | 0.00004 → 0.003 | **the policy hardly moves**: KL is 10–20× lower than C at a similar zero-variance share |
| GRPO-D2 (filtered pool, from SFT) | 55.4% | 3.57 | 0.0004 → 0.048 | filtering restores signal **and** the policy does move, yet test accuracy is unchanged (S3b: 0.0 pp) |

## 3. What the evidence says

These answers are conditional on this benchmark, one seed and the frozen recipe.

1. **High starting accuracy (supported).** SFT solves 87.5% of training prompts in all 8 samples, and 94.8% of samples are correct, so GRPO after SFT receives about 0.9 informative groups per step. **This is not specific to SFT:** GRPO from base drives *its own* pool to the same saturation (81% all-correct by step 150, 87% by 300). Zero variance is the steady state of this binary-reward GRPO on this pool, whatever the starting checkpoint.
2. **Insufficient reward variation is not the whole explanation.** D2 had **3.6 informative groups per step** (4× arm D), and its policy moved (KL 0.048 per token), yet it gained 0.0 pp on test. More signal did not convert into accuracy. Saturation is therefore a contributing factor, not the sole cause.
3. **All-wrong prompts are what separates SFT from GRPO (supported).**
   - **Why GRPO is stuck there:** all-wrong groups also have zero advantage, so GRPO cannot learn a prompt on which it never samples the right answer.
   - **The floor:** GRPO-C keeps 5.7–7.1% all-wrong prompts, mostly dataset-irrelevance NO_CALL prompts where it calls a tool anyway: 119 of 213 at step 150.
   - **SFT removes it:** its supervised label reaches exactly these prompts, cutting all-wrong prompts to 1.7%.
   - **The connection to the main result:** this matches the main error difference: false calls on NO_CALL items fall to 9% with SFT vs 17% with GRPO-C (D-076).
4. **Limited training diversity / dataset ceiling (supported).**
   - **What the training pool contains:** no hard-track (lexically competitive) items and no BFCL / When2Call-test families.
   - **Where SFT's remaining signal is:** on dev, SFT still has mixed outcomes on 37% of hard items and 34% of family items, against 7.6% on seen-tool and 11% on unseen-tool items.
   - **The ceiling:** on the opened test, SFT is already at 97–99% on seen, unseen and NO_CALL (`results/PT_R1_audit.json`). The remaining errors sit in tracks GRPO never trains on.
5. **Label noise (possible; unverified).**
   - **The candidates:** 51 training prompts (1.7%) are always wrong under SFT; 27 of them are dataset-irrelevance NO_CALL prompts where SFT consistently calls a tool.
   - **What they could be:** mislabelled items or genuinely hard ones. Without human labels the two cannot be told apart; the annotation packet covers the analogous evaluation items.
6. **Sampling behaviour (minor).** Samples are short (3–4 tokens) and at T = 1 nearly deterministic after SFT (entropy estimate 0.03 nats per token at the start of D). The policy rarely explores alternatives, which is the same high-accuracy effect seen from the sampling side.
7. **Optimisation limitations (possible).** At lr 1e-5, β 0.04 and about 1 informative group per step, arm D moved the policy very little (KL ≤ 0.003). Whether a larger learning rate or a smaller KL coefficient would help is **untested**; changing them would be a new pre-registered experiment, not part of this replication.

**Conclusion:** under a binary decision reward, GRPO on this pool runs out of informative groups whatever the starting point. It cannot learn from prompts it never solves, which is exactly where SFT's labels help. More signal (D2) did not translate into test gains either, because the remaining errors lie in item types (hard distractors, other request families) that the training pool does not contain.
