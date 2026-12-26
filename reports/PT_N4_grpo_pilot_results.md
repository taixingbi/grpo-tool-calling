# Paper 1 — N4: GRPO pilot results

**Decision:** D-087 (window n4g). The first attempt failed in D-086; see "History" at the end.

**Status:** **COMPLETED.** This is a registered pilot with one seed, so the results are exploratory.

**Evaluation set:** the N2 eval split was already inspected in D-086, so it is **no longer a sealed confirmatory set**. It is used here for the registered pilot comparison only. Any confirmatory claim needs a fresh confirmation set.

## Setup (as registered in D-085; deviations registered in D-087 before training)

**Unchanged from registration:**

| Item | Value |
|---|---|
| Start | `ckpt/pt/n3/hn_merged`: S-HN step 248 (the frozen dev selection of D-086), merged |
| Pool | the N2 hard-negative GRPO pool (1,200 prompts; K 5–100) |
| Group size | G = 8 |
| Groups trained per step | 8 (64 trained rollouts per step) |
| Learning rate | 1e-5 |
| KL | k3, β = 0.04 |
| Clipping | 0.2 |
| Budget | 75 steps, saved every 25; 30-minute limit per arm |
| Reward | 1 = correct decision, 0 = anything else |

**Arms:**
- **uni:** uniform sampling.
- **dyn:** dynamic sampling. Draws 16 prompts and trains on 8 groups, mixed-reward groups first.
- **anchor:** label anchoring. In an all-wrong group, the last rollout is replaced by the gold decision.

**Memory-only deviations:**
- **Generation chunk:** 64 → 16 rollouts per `generate()` call.
- **Allocator:** `PYTORCH_ALLOC_CONF=expandable_segments:True`.
- **Preflight:** one full dyn step on the 16 longest prompts (all K = 100, up to 2,415 tokens; 128 rollouts) peaked at **9.08 GiB reserved** (of 23.6 GiB) and took 92 s. Chunk 16 was kept, so no further reduction was needed.
- **Side effect:** the sampled rollouts differ from those a 64-chunk run would have drawn.

**Selection:** dev only (the unchanged `pt_r_select.py` rule) among step 25, step 50 and the last saved step. Selections were frozen in `results/PT_N4G_freeze.json` (01:36:44Z) before any eval output was read.

## Compute (gpu-node-1, RTX 3090)

| Arm | Steps done | Stopped by | Train GPU-min | s / step (rollout / ref / train) | Rollouts generated / trained | Tokens | Peak reserved | GPU util. | Max temp |
|---|---:|---|---:|---|---|---:|---:|---:|---:|
| uni | 74 | 30-min limit | 30.1 | 24.4 (5.6 / 2.7 / 16.0) | 4,736 / 4,736 | 3.15 M | 9.11 GB | 96.8% | 74 °C |
| dyn | 59 | 30-min limit | 30.3 | 30.8 (11.3 / 2.8 / 16.6) | **7,552** / 3,776 | 2.62 M | 9.13 GB | 97.2% | 74 °C |
| anchor | 74 | 30-min limit | 30.2 | 24.5 (5.6 / 2.7 / 16.1) | 4,736 / 4,736 | 3.15 M | 9.11 GB | 96.7% | 74 °C |

**Checkpoints:**
- **Saved:** step 25, step 50, and the last step (74 / 59 / 74).
- **Dev-selected:** **uni025, dyn050, anc025**.

**Window n4g:**
- **Times:** 23:42–01:36 UTC.
- **Shared-service downtime:** 6,829 s.
- **Breakdown:** preflight 99 s; serving and evaluation 1,228 s.
- **Restore:** the 7B service was restored by the close script and verified again independently (health 200, model listed, chat "OK", GPU 20.2 GB).
- **gpu-node-2:** not contacted.

## Dev (selection data; 960 items)

| Checkpoint | Joint | Tool items | NO_CALL |
|---|---:|---:|---:|
| start (n4grpo) | 71.8 | 70.8 | 74.6 |
| uni 25 / 50 / 74 | **72.5** / 71.5 / 71.7 | 74.4 / 70.6 / 71.4 | 66.7 / 74.2 / 72.5 |
| dyn 25 / 50 / 59 | 71.8 / **72.4** / 71.8 | 71.8 / 73.3 / 71.8 | 71.7 / 69.6 / 71.7 |
| anchor 25 / 50 / 74 | **72.8** / 71.9 / 72.2 | 74.9 / 71.5 / 72.6 | 66.7 / 72.9 / 70.8 |

**Dev joint accuracy is flat** (71.5–72.8) across checkpoints. Tool and NO_CALL move in opposite directions from checkpoint to checkpoint, so the dev rule picks a point on an oscillating call / no-call trade-off.

## N2 eval (600 requests × K 5 / 10 / 20 / 50 / 100 = 3,000 items; paired, request-clustered 95% CIs)

**Absolute accuracies (%):**

| Arm | Joint | Correct-tool (tool items) | NO_CALL (no-call items) | Wrong tool | Missed call | Unnecessary call | Unseen tool | Held-out family |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S-HN start (merged) | 71.5 | 70.9 | **73.2** | 10.0 | 18.8 | 26.7 | 76.7 | 61.3 |
| G-uni | 72.4 | 74.8 | 65.2 | 11.7 | 12.9 | 34.7 | 80.3 | 65.7 |
| G-dyn | 72.3 | 73.6 | 68.5 | 11.0 | 15.0 | 31.3 | 79.5 | 64.4 |
| G-anchor | 72.4 | **74.9** | 65.1 | 11.8 | 12.7 | 34.8 | 80.4 | 65.9 |
| S-HN LoRA (D-086) | 71.9 | 71.2 | 73.9 | 10.2 | 18.2 | 26.0 | 77.1 | 61.7 |
| S-ctrl | 61.1 | 74.9 | 19.7 | 13.4 | 11.0 | 79.9 | 82.5 | 68.4 |
| S-conv | 64.5 | 81.6 | 13.2 | 16.1 | 1.8 | 86.7 | 88.3 | 75.9 |

**Merge consistency:** merged start − LoRA S-HN = −0.4 [−0.8, −0.0] overall. This is a small bf16 merge effect; the merged start is the primary reference because it has identical weights to the GRPO initialisation.

**Each GRPO arm minus its start (pp):**

| | G-uni | G-dyn | G-anchor |
|---|---|---|---|
| Overall | +0.9 [−0.0, +1.9] | +0.8 [+0.0, +1.6] | +1.0 [+0.0, +1.9] |
| **Correct-tool, tool items** | **+3.9 [+3.0, +4.8]** | **+2.7 [+1.8, +3.6]** | **+4.0 [+3.1, +4.9]** |
| **NO_CALL, no-call items** | **−8.0 [−10.3, −6.0]** | **−4.7 [−6.4, −3.1]** | **−8.1 [−10.5, −6.0]** |
| Missed-call rate (tool items) | −5.9 [−7.0, −4.8] | −3.8 [−4.8, −2.8] | −6.1 [−7.2, −5.1] |
| Wrong-tool rate (tool items) | +1.7 [+1.2, +2.4] | +1.0 [+0.4, +1.6] | +1.8 [+1.2, +2.5] |
| Unnecessary-call rate (no-call items) | +8.0 | +4.7 | +8.1 |
| K = 50 + 100, all items | +0.0 [−1.5, +1.6] | +0.3 [−1.0, +1.7] | +0.8 [−0.8, +2.3] |
| K = 50 + 100, tool items | +3.9 [+2.6, +5.3] | +2.9 [+1.6, +4.3] | +4.6 [+3.1, +6.1] |
| Unseen tool | +3.6 [+2.1, +5.1] | +2.8 [+1.5, +4.1] | +3.7 [+2.3, +5.3] |
| Held-out family | +4.4 [+2.8, +6.1] | +3.1 [+1.5, +4.8] | +4.5 [+2.9, +6.3] |
| Tool-item accuracy rises without NO_CALL loss (secondary) | **no** | **no** | **no** |

**Accuracy at each K (joint; correct-tool / NO_CALL):**

| K | Start | G-uni | G-dyn | G-anchor |
|---|---|---|---|---|
| 5 | 82.2 (79.6 / 90.0) | 83.3 (82.2 / 86.7) | 82.7 (80.7 / 88.7) | 83.7 (82.7 / 86.7) |
| 10 | 76.2 | 78.0 | 77.5 | 77.5 |
| 20 | 72.5 (70.7 / 78.0) | 74.2 (75.8 / 69.3) | 74.2 (74.7 / 72.7) | 73.0 (74.9 / 67.3) |
| 50 | 65.5 | 65.0 | 65.2 | 65.5 |
| 100 | 61.0 (63.6 / 53.3) | 61.5 (67.6 / 43.3) | 62.0 (67.1 / 46.7) | 62.5 (68.4 / 44.7) |

## Answer to the key question

**Can GRPO improve correct-tool selection without sacrificing NO_CALL? No, not in this pilot.** All three arms raise correct-tool accuracy by 2.7–4.0 pp and lower NO_CALL accuracy by 4.7–8.1 pp. GRPO partly reverses the abstention shift that hard-negative SFT introduced.

**A post-freeze exploratory check** (`results/PT_N4G_posthoc_threshold.json`; not registered) shows that the tool-item gain is a change in the call threshold, not better selection:

| Measure | G-uni | G-dyn | G-anchor |
|---|---|---|---|
| Tool items where both the start and GRPO call a tool: accuracy change | +0.1 [−0.1, +0.3] (n = 1,819) | +0.3 [−0.2, +0.7] | +0.2 [−0.1, +0.6] |
| Start missed the call, GRPO called: correct / wrong | 87 / 41 | 62 / 27 | 87 / 45 |
| Selection accuracy given a call (start 87.6) | 86.4 | 87.0 | 86.4 |

## Earlier identical items (descriptive; already inspected; Kimi from existing predictions, no new calls)

| Arm | Paper 1 confirm hard (300) | Baseline scale K = 50 | K = 100 |
|---|---:|---:|---:|
| S-HN start | 49.0 | 73.0 | 68.7 |
| G-uni | 55.0 | 74.7 | 71.0 |
| G-dyn | 52.3 | 73.3 | 70.3 |
| G-anchor | 55.0 | 74.7 | 71.3 |
| S-conv | **77.7** | **75.3** | **71.7** |
| Kimi K3.1 | 90.7 | 83.3 | 82.3 |

**On these items GRPO recovers part of S-HN's loss, but no arm beats S-conv.** The Kimi gaps (−13.0 pp hard, −10.6 pp at K = 100) are unchanged.

## Position, confusion and label sensitivity

**Gold position (K = 100, tool items; first / middle / last quarter):**
- start: 60.4 / 65.9 / 62.0;
- G-anchor: 67.0 / 71.8 / 63.6.

There is no recency or primacy pull in either model.

**Semantic confusion:**
- **More wrong-tool errors under GRPO**, because it calls more often (K = 100: 63 → 75–77).
- **Similar near-miss shares:**

  | Wrong pick is the most gold-similar distractor | Start | GRPO |
  |---|---:|---:|
  | K = 5 | 36% | 32–36% |
  | K = 100 | 19% | 16–19% |

- **Interpretation:** errors at K = 100 stay diffuse. GRPO did not reduce semantic near-miss confusion.

**Flagged-ambiguous items (16%):**

| Items | Start (joint) | GRPO (joint) |
|---|---:|---:|
| Flagged | 58.8 | 61.7–63.3 |
| Unflagged | 73.9 | 74.2–74.4 |

On unflagged items the paired deltas are unchanged: tool +3.9, NO_CALL −8.0 for G-uni. This is a sensitivity analysis only; nothing was relabelled.

## History (D-086)

**The first attempt (window n4) failed:**
- **Cause:** CUDA OOM in step 2 of G-uni (64 rollouts per generate call on K = 100 prompts).
- **Effect:** the plan aborted before G-dyn and G-anchor.
- **Leftovers:** its step-1 log remains in `results/pt_runs/n4/node_logs/uni.log` and was not reused.
