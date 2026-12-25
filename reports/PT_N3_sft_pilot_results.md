# Paper 1 — N3: hard-negative SFT pilot results (one seed)

**Decision:** D-086.

**Status:** **measured, pilot** (one seed per arm).

**Data:**
- results: `results/PT_N_comparison.json` (aggregates);
- freeze: `results/PT_N_freeze.json` (21:06:19 UTC). It holds the selections and the sha256 of every sealed output, and was written **before** any sealed N2-eval output was read.

**Evaluation set:** the **new sealed N2 eval split** (600 requests × K = 5, 10, 20, 50, 100 = 3,000 items; every candidate set is hard-negative constructed). It is a different dataset from every earlier Paper 1 benchmark; numbers are not comparable across datasets.

## Runs (window n4, gpu-node-1; inference and training on one RTX 3090)

| Arm | Data | Train wall | s / step | Peak memory (nvidia-smi / reserved) | Max temperature | Mean utilisation | Tokens | Dev selection (dev joint) |
|---|---|---:|---:|---|---:|---:|---:|---|
| S-HN | `train_hn` (hard negatives) | 1,428 s | 5.71 | 23.3 / 23.0 GB | 72 °C | 97.5% | 2.71 M | step 248 (71.7%; 65.7 / 70.3 / 71.7 at 124 / 186 / 248) |
| S-ctrl | `train_ctrl` (the same requests, random distractors) | 1,389 s | 5.56 | 21.9 / 21.5 GB | 73 °C | 97.4% | 2.64 M | step 248 (61.4%) |
| S-HN-cur | `train_hn` in difficulty order, no shuffle | 1,087 s (length-sorted batches pad less) | 4.35 | 23.5 / 23.2 GB | 73 °C | 96.5% | 2.71 M | step 186 (56.6%; 46.4% at 248) |

**Common setup:** 4,000 examples, 250 optimizer steps (one epoch), effective batch 16 (2 × 8), lr 1e-4 cosine, LoRA r16. **References** (existing checkpoints): S-conv (original SFT, seed 42), G-conv (original GRPO from base, 150 steps), base.

## Sealed N2 eval (request-clustered 95% CIs)

**Joint accuracy and error rates** (all 3,000 items; rates in %):

| Arm | Joint [95% CI] | NO_CALL acc. | Tool acc. | Wrong tool | Missed call | Unnecessary call | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | 50.8 [49.0, 52.6] | 13.7 | 63.2 | 28.0 | 5.6 | 74.1 | 5.4 |
| S-conv | 64.5 [62.7, 66.2] | 13.2 | **81.6** | 16.1 | **1.8** | 86.7 | 0.5 |
| G-conv | 54.8 [53.0, 56.5] | 10.3 | 69.6 | 25.6 | 2.4 | 82.7 | 3.6 |
| S-ctrl | 61.1 [59.4, 62.9] | 19.7 | 74.9 | 13.4 | 11.0 | 79.9 | 0.6 |
| **S-HN** | **71.9** [70.2, 73.5] | **73.9** | 71.2 | **10.2** | 18.2 | **26.0** | 0.3 |
| S-HN-cur | 57.3 [55.5, 59.1] | 3.7 | 75.2 | 21.4 | 2.6 | 95.2 | 0.9 |

**By track:**

| Arm | Seen tools | Unseen tools | Held-out families | NO_CALL |
|---|---:|---:|---:|---:|
| Base | 60.4 | 70.9 | 58.1 | 13.7 |
| S-conv | **80.5** | **88.3** | 75.9† | 13.2 |
| G-conv | 68.5 | 77.3 | 62.9† | 10.3 |
| S-ctrl | 73.9 | 82.5 | 68.4 | 19.7 |
| **S-HN** | 74.8 | 77.1 | 61.7 | **73.9** |
| S-HN-cur | 77.3 | 80.5 | 67.6 | 3.7 |

† Held-out families are **unseen only for the N2-trained arms.** S-conv and G-conv were trained on those tools.

**By K** (joint accuracy, %):

| Arm | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 |
|---|---:|---:|---:|---:|---:|
| Base | 64.8 | 54.8 | 50.7 | 45.5 | 38.2 |
| S-conv | 74.0 | 67.8 | 64.3 | 58.5 | 57.7 |
| S-ctrl | 71.0 | 65.0 | 62.3 | 54.3 | 53.0 |
| **S-HN** | **82.3** | **77.0** | **72.2** | **66.5** | **61.3** |
| S-HN-cur | 63.2 | 61.0 | 59.8 | 54.2 | 48.3 |

**Ambiguity sensitivity** (sensitivity analysis only; not a replacement for the primary evaluation):

| Arm | All 3,000 | Unflagged (2,515) | Flagged (485) |
|---|---:|---:|---:|
| S-HN | 71.9 | 74.4 | 59.0 |
| S-ctrl | 61.1 | 61.9 | 57.1 |
| S-conv | 64.5 | 63.6 | 68.9 |

## Paired comparisons (request-clustered 95% CI, pp)

| Comparison | All | Tool items | K = 50 + 100 | NO_CALL | Unseen tools | Held-out families |
|---|---|---|---|---|---|---|
| **S-HN − S-ctrl** (data effect) | **+10.7** [+7.9, +13.7] | **−3.7** [−6.0, −1.5] | +10.3 [+7.2, +13.4] | **+54.1** [+48.9, +59.3] | −5.5 [−9.1, −2.0] | −6.7 [−11.3, −2.3] |
| S-HN-cur − S-HN (curriculum) | −14.6 [−18.0, −11.2] | +4.0 [+1.5, +6.5] | −12.7 | −70.1 [−75.2, −65.1] | +3.5 [−0.7, +7.6] | +5.9 [+0.8, +11.1] |
| S-HN − S-conv | +7.4 [+4.2, +10.9] | −10.4 [−12.8, −8.0] | +5.8 | +60.7 | −11.2 | −14.1† |
| S-ctrl − S-conv | −3.3 [−4.8, −1.9] | −6.6 | −4.4 | +6.5 | −5.7 | −7.5† |

**Error-rate decomposition, S-HN − S-ctrl** (tool items):
- **Wrong-tool rate:** −3.2 [−4.7, −1.6].
- **Missed-call rate:** **+7.2** [+5.1, +9.4].
- **NO_CALL accuracy:** +62 pp at K = 5 and +37 pp at K = 100.

These rates come from an inline paired-bootstrap snippet over the same sealed files, appended to `PT_N_comparison.json` as `error_rate_pairs`.

## Findings

1. **Hard-negative SFT's overall gain is mostly NO_CALL behaviour, not better tool discrimination.**
   - **Where the old models fail:** on NO_CALL items surrounded by plausible (BM25-similar) tools, every earlier model over-calls (10–20% correct).
   - **What S-HN learns:** to abstain (73.9%).
   - **The cost:** on tool items it is **worse** than the matched control (−3.7 pp), because it misses more calls (+7.2 pp), although it picks the wrong tool slightly less often (−3.2 pp).
2. **The trade-off generalises badly to earlier benchmarks** (descriptive; identical items, already analysed):
   - **Paper 1 confirm hard track (300):** S-HN 49.0% vs S-conv 77.7%, S-ctrl 66.0%, Kimi 90.7%.
   - **Baseline scale K = 50 / 100:** S-HN 72.3 / 69.3 vs S-conv 75.3 / 71.7.
   - **Interpretation:** the abstention shift turns hard tool items into missed calls.
3. **Curriculum ordering is harmful here:** −14.6 pp overall; NO_CALL collapses to 3.7%.
   - **Likely cause:** the sort key (K, then mean gold–distractor cosine) puts all NO_CALL items of a given K *before* that K's tool items, and the largest-K, most similar tool items last. The final checkpoint is dev-worst (46.4%).
   - **A confound, not a property of curricula:** the ordering correlates with the label.
4. **Position sensitivity at K = 100:**

   | Arm | Gold in first quarter | Middle | Last quarter |
   |---|---:|---:|---:|
   | Base | 63.2 | 47.1 | 38.0 |
   | S-conv | 81.1 | 74.0 | 76.0 |
   | S-HN | 60.4 | 67.3 | 62.0 |

   - **Base:** strong primacy.
   - **Trained arms:** no consistent positional pattern, so position does not explain the differences.
5. **Semantic confusion:** among remaining wrong-tool errors, the chosen tool is still the most gold-similar distractor more often than chance.

   | Arm | Rank-1 at K = 5 | Rank-1 at K = 100 |
   |---|---:|---:|
   | S-HN | 37% | 18% |
   | S-ctrl | 21% | 21% |
   | S-conv | 29% | 14% |

   - **Error counts:** S-HN makes fewer wrong-tool errors in total (35 / 39 / 63 at K = 5 / 20 / 100, vs 43 / 56 / 67 for S-ctrl). Its remaining errors are concentrated on the closest competitors.
   - **Partial support for H1:** hard negatives reduce, but do not remove, near-miss selection.
6. **Compute:** the arms are matched on examples, steps and tokens (2.71 M vs 2.64 M). The curriculum's shorter wall time reflects less padding, not less data.
