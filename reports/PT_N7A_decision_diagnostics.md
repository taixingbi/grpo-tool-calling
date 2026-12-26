# Paper 1 — N7-A: decision-decoupling diagnostics (CPU only)

**Decision:** D-089.

**Data:** existing predictions only.
- **No inference and no training.**
- **Node contact:** gpu-node-1 and gpu-node-2 were not contacted.
- **Paid calls:** none.

**Code:**
- `paper1-post-training/eval/pt_n7a_diagnostics.py` → `results/PT_N7A_diagnostics.json`;
- figures: `pt_n7_figures.py`.

**Status:** **diagnostic, not confirmatory.**
- **Why:** the N2 eval was inspected in D-086 / D-087.
- **Historical benchmarks:** reported separately.
- **Exploratory parts:** the two-stage composite is exploratory and labelled as such.

## 1. The two decisions and how they are measured

| Decision | Question | Measure used here |
|---|---|---|
| **1. When to call** | does a suitable tool exist? | call rate, call precision / recall, NO_CALL accuracy, **call AUROC** (threshold-free) |
| **2. Which tool** | which candidate? | wrong-tool rate, accuracy on a **common called subset** (paired), and the discrimination part of the decomposition |

**Call score.** Every stored local prediction carries first-token probabilities from the greedy request (top-20 log-probs):
- `p_call`: the mass of first tokens that are prefixes of a candidate name;
- `p_nc`: the mass of prefixes of `NO_CALL`;
- shared prefixes are split evenly.

Then **s = log p_call − log p_nc**.
- **Agreement:** the greedy decision agrees with sign(s) on 96.6–99.4% of items.
- **Base model:** for 17.5% of items `NO_CALL` is not in the top 20 tokens (p_nc floored at 1e-12), which compresses its scores.
- **Kimi:** has no scores, so only greedy metrics are reported for it.

### Metric denominators (exact)

| Metric | Numerator / denominator |
|---|---|
| Joint accuracy | (correct_tool + correct_no_call) / all items |
| Call rate | items whose prediction is a candidate tool / all items (invalid outputs count as neither call nor NO_CALL) |
| Call precision | called items whose label is tool / called items (Decision 1 only) |
| Call recall | tool items that were called / tool items |
| End-to-end call precision | correct_tool / called items |
| NO_CALL accuracy | correct_no_call / NO_CALL items |
| Unnecessary-call rate | unnecessary_call / NO_CALL items |
| Missed-call rate | missed_call / tool items |
| Wrong-tool rate | wrong_tool / tool items |
| Correct-tool accuracy | correct_tool / tool items |
| Conditional tool accuracy | correct_tool / tool items **the model called**. A model-selected subset: **not a causal comparison across models** |
| Call AUROC | P(s_tool item > s_NO_CALL item), ties ½; tool items positive |

## 2. Per-model decision metrics (N2 eval, 3,000 items = 2,250 tool + 750 NO_CALL; %)

| Arm | Joint | Call rate | Call prec. | Call recall | NO_CALL acc. | Unnecessary | Missed | Wrong tool | Correct-tool | Cond. tool acc. | **Call AUROC** [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base | 50.8 | 86.9 | 78.7 | 91.2 | 13.7 | 74.1 | 5.6 | 28.0 | 63.2 | 69.2 | 0.586 [0.542, 0.626] |
| S-conv (original SFT) | 64.5 | 94.9 | 77.2 | 97.6 | 13.2 | 86.7 | 1.8 | 16.1 | **81.6** | 83.5 | 0.659 [0.615, 0.699] |
| G-conv (original GRPO) | 54.8 | 92.0 | 77.5 | 95.2 | 10.3 | 82.7 | 2.4 | 25.6 | 69.6 | 73.1 | 0.626 [0.580, 0.666] |
| S-ctrl (matched control) | 61.1 | 86.2 | 76.8 | 88.3 | 19.7 | 79.9 | 11.0 | 13.4 | 74.9 | 84.9 | 0.612 [0.567, 0.653] |
| **S-HN** (hard-negative SFT) | 71.9 | 67.6 | **90.4** | 81.4 | **73.9** | 26.0 | 18.2 | **10.2** | 71.2 | 87.5 | **0.870 [0.843, 0.896]** |
| S-HN-cur (curriculum) | 57.3 | 96.2 | 75.3 | 96.6 | 3.7 | 95.2 | 2.6 | 21.4 | 75.2 | 77.8 | 0.450 [0.405, 0.495] |
| S-HN start (merged) | 71.5 | 67.3 | 90.1 | 80.9 | 73.2 | 26.7 | 18.8 | 10.0 | 70.9 | 87.6 | 0.867 [0.839, 0.893] |
| G-uni | 72.4 | 73.6 | 88.2 | 86.5 | 65.2 | 34.7 | 12.9 | 11.7 | 74.8 | 86.4 | 0.864 [0.836, 0.890] |
| G-dyn | 72.3 | 71.2 | 89.0 | 84.5 | 68.5 | 31.3 | 15.0 | 11.0 | 73.6 | 87.0 | 0.867 [0.840, 0.893] |
| G-anchor | 72.4 | 73.7 | 88.2 | 86.7 | 65.1 | 34.8 | 12.7 | 11.8 | 74.9 | 86.4 | 0.864 [0.835, 0.890] |

**Paired call-AUROC differences** (request-clustered bootstrap):

| Comparison | Δ AUROC [95% CI] |
|---|---|
| S-HN − S-ctrl | **+0.259 [+0.227, +0.293]** |
| S-HN − S-conv | +0.212 [+0.180, +0.246] |
| S-conv − Base | +0.073 [+0.031, +0.114] |
| G-uni − start | −0.003 [−0.005, −0.001] |
| G-dyn − start | −0.000 [−0.004, +0.004] |
| G-anchor − start | −0.004 [−0.006, −0.001] |

Dev AUROCs give the same ordering (S-HN 0.853, S-ctrl 0.618, S-conv 0.686, G-uni 0.846).

## 3. Transitions and decomposition (paired, identical items)

**How the decomposition works.** On tool items, the change in correct-tool accuracy from A to B splits **exactly** into two parts:
- **Call-behaviour part:** (NO_CALL or invalid → correct) − (correct → NO_CALL or invalid);
- **Discrimination part:** (wrong → correct) − (correct → wrong).

**Common called subset:** the paired accuracy on tool items that **both** models called. This is the same items for A and B, but it is still a subset selected by both models (see §5).

| A → B | Δ correct-tool [CI] | Call-behaviour part | **Discrimination part** | Common called subset: n, Δ | Δ NO_CALL acc. |
|---|---|---|---|---|---|
| Base → S-conv | +18.4 [+16.1, +20.8] | +6.0 | **+12.4 [+10.4, +14.5]** | 2,021; +13.9 [+11.5, +16.1] | −0.5 |
| Base → S-HN | +8.0 | −3.2 | **+11.2 [+9.5, +13.2]** | 1,720; +14.7 | +60.1 |
| S-ctrl → S-HN | −3.7 [−5.9, −1.5] | −5.9 [−7.8, −3.9] | **+2.1 [+1.1, +3.2]** | 1,751; +2.7 [+1.4, +4.2] | +54.1 |
| S-conv → S-HN | −10.4 [−12.8, −8.0] | −10.9 [−13.0, −8.9] | +0.6 [−0.7, +1.8] | 1,817; +0.7 [−0.7, +2.2] | +60.7 |
| S-HN → S-HN-cur | +4.0 | +7.9 | −3.9 [−5.3, −2.5] | 1,784; −4.9 | −70.1 |
| start → G-uni | +3.9 [+3.0, +4.8] | **+3.8 [+2.9, +4.8]** | +0.1 [−0.0, +0.3] | 1,819; +0.1 [−0.1, +0.3] | −8.0 |
| start → G-dyn | +2.7 | +2.4 | +0.2 [−0.1, +0.6] | 1,812; +0.3 | −4.7 |
| start → G-anchor | +4.0 | +3.8 | +0.2 [−0.0, +0.4] | 1,819; +0.2 | −8.1 |
| G-uni → G-anchor | +0.1 | +0.0 | +0.0 | 1,938; +0.1 | −0.1 |

**Transition counts, start → G-uni (2,250 tool items):**

| Transition | Count |
|---|---:|
| NO_CALL → correct | **87** |
| NO_CALL → wrong | **41** |
| correct → NO_CALL | 1 |
| wrong → correct | 3 |
| correct → wrong | 1 |
| NO_CALL items, abstain → call | 60 |
| NO_CALL items, call → abstain | 0 |

**Transition counts, S-ctrl → S-HN:**

| Transition | Count |
|---|---:|
| NO_CALL → correct | 46 |
| NO_CALL → wrong | 35 |
| correct → NO_CALL | **178** |
| wrong → NO_CALL | 58 |
| wrong → correct | **86** |
| correct → wrong | 38 |
| NO_CALL items, call → abstain | 406 |

Matrices: `reports/figures/pt_n7_transitions.svg`.

## 4. Matched call rate, downward only (exact; τ fitted on dev)

**Method:** each arm abstains on its own calls with s < τ. τ is chosen on **dev** so that the arm's dev call rate equals the reference's dev call rate, then applied unchanged to eval. Turning a call into NO_CALL has a known outcome, so no inference is needed.

| Arm, matched to reference | Eval call rate (arm / ref) | Joint Δ vs ref | Correct-tool Δ | NO_CALL Δ |
|---|---|---|---|---|
| **G-uni → S-HN start** | 67.8 / 67.3 | **+0.1 [−0.5, +0.7]** | +0.0 [−0.6, +0.7] | +0.4 [−1.1, +1.7] |
| G-dyn → S-HN start | 68.2 / 67.3 | +0.5 [−0.2, +1.2] | +0.7 [−0.2, +1.5] | +0.0 [−1.2, +1.3] |
| G-anchor → S-HN start | 67.9 / 67.3 | +0.3 [−0.3, +0.9] | +0.2 [−0.4, +0.8] | +0.4 [−1.1, +1.7] |
| **S-ctrl → S-HN** | 67.2 / 67.6 | **−12.4 [−14.8, −10.1]** | −6.3 [−8.8, −3.9] | −30.5 [−35.5, −25.6] |
| **S-conv → S-HN** | 69.4 / 67.6 | **−9.7 [−12.1, −7.3]** | −3.5 [−5.9, −0.9] | −28.4 [−33.5, −23.6] |
| Base → S-HN | 69.2 / 67.6 | −24.3 | −18.9 | −40.7 |
| G-conv → S-HN | 72.4 / 67.6 | −18.6 | −12.5 | −36.9 |
| S-HN-cur → S-HN | 65.5 / 67.6 | −26.0 | −20.2 | −43.5 |

**What this shows:**
- **Calibration reproduces GRPO.** Applied to the GRPO arms, a dev-fitted threshold recovers the S-HN start to within ±1 pp on every track. Unseen family is the one exception: G-uni −1.2 [−2.3, −0.3].
- **Calibration does not reproduce hard-negative SFT.** A dev-fitted threshold on S-ctrl or S-conv lands 10–12 pp below S-HN. Their call scores rank tool vs NO_CALL items far worse (AUROC 0.61–0.66 vs 0.87).
- **The upward direction is untested.** Would S-HN, calling as often as S-conv, match S-conv's tool accuracy? That needs the tool S-HN would pick on items it declined: N7-B.

Curves: `pt_n7_tool_vs_nocall.svg`, `pt_n7_call_rate_vs_accuracy.svg`.

## 5. Selection bias in conditional accuracy

**Conditional tool accuracy is selection-biased.**
- **The numbers:** it is higher for S-HN (87.5%) than for S-conv (83.5%).
- **The cause:** S-HN abstains on 18% of tool items, disproportionately the harder ones. Its accuracy on the items it keeps is therefore inflated.
- **The paired test removes this.** On the 1,817 tool items both models called, S-HN − S-conv = **+0.7 [−0.7, +2.2]**: no difference in discrimination.
- **A residual bias remains:** "both called" still excludes items either model declined, so the common-subset result describes discrimination where both models are confident.
- **The complete answer** is forced-choice accuracy on **all** tool items (N7-B).

## 6. Candidate-set complexity (eval subsets)

### By candidate-set size K (S-HN start)

| K | Joint | Call AUROC | Missed | Unnecessary | Wrong tool | Cond. tool acc. |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 82.2 | 0.947 | 13.1 | 10.0 | 7.3 | 91.6 |
| 10 | 76.2 | 0.911 | 16.2 | 19.3 | 9.1 | 89.1 |
| 20 | 72.5 | 0.865 | 20.7 | 22.0 | 8.4 | 89.3 |
| 50 | 65.5 | 0.814 | 22.2 | 36.0 | 11.1 | 85.6 |
| 100 | 61.0 | 0.772 | 21.8 | 46.0 | 14.0 | 82.0 |

**Both decisions degrade with K:**
- **Decision 1:** call AUROC falls 0.95 → 0.77 (S-conv 0.74 → 0.60), and unnecessary calls rise from 10% to 46%.
- **Decision 2:** the wrong-tool rate doubles (7 → 14%) and conditional accuracy falls by 10 pp. The latter is selection-biased, so the forced-choice test in N7-B is needed.

### Original SFT's tool-choice gain over base, by K

The discrimination part of Base → S-conv grows with K:

| K | Discrimination part (pp) |
|---|---:|
| 5 | +7.1 |
| 10 | +12.0 |
| 20 | +14.9 |
| 50 | +11.6 |
| 100 | +16.7 |

### GRPO by K and subset

**GRPO's effect is call behaviour at every K and in every subset** (call part +2.7 to +5.1; discrimination part −0.2 to +0.7).

### Other subsets (S-ctrl → S-HN; S-HN call AUROC)

| Subset | Discrimination part | Call part | S-HN call AUROC |
|---|---|---|---:|
| Semantic-hard (top-distractor cosine ≥ 0.758) | **+3.4 [+1.7, +5.2]** | −3.0 | 0.872 |
| Semantic-easy | +0.9 [−0.2, +2.1] | −8.7 | 0.869 |
| Lexical-high (request–distractor Jaccard ≥ 0.179) | **+3.3 [+1.5, +5.1]** | −5.7 | 0.873 |
| Lexical-low | +1.3 [+0.2, +2.5] | −6.0 | 0.908 |
| Unseen tool | +0.8 [−0.5, +2.1] | −6.3 | 0.897 |
| Held-out family | +2.4 [+0.7, +4.3] | −9.1 | 0.813 |
| Flagged-ambiguous (16%) | +3.9 [+0.8, +7.0] | −2.1 | 0.861 |
| Unflagged | +1.6 [+0.7, +2.7] | −6.9 | 0.873 |

**Hard negatives do help discrimination where distractors are hard.** S-HN's small gain over S-ctrl concentrates in the semantic-hard, lexical-high and flagged subsets. Against S-conv there is no discrimination gain in any subset (−0.7 to +1.3, all CIs include 0).

Figure: `pt_n7_error_by_k.svg`.

## 7. Historical benchmarks (separate; Kimi only here, from existing predictions)

### Paper 1 confirm hard (300 tool items)

| Arm | Joint | Call rate | Missed | Wrong | Cond. tool acc. |
|---|---:|---:|---:|---:|---:|
| S-conv | 77.7 | 93.3 | 6.7 | 15.7 | 83.2 |
| S-HN | 49.0 | 59.3 | 40.7 | 10.3 | 82.6 |
| G-uni | 55.0 | 66.0 | 33.7 | 11.0 | 83.3 |
| Kimi K3.1 | **90.7** | 98.3 | 1.7 | 7.7 | 92.2 |

**Gap decomposition** (Δ correct-tool, pp):

| A → B | Total | Call part | Discrimination part | Common subset |
|---|---:|---:|---:|---|
| S-conv → Kimi | +13.0 | +5.0 | **+8.0 [+4.0, +12.3]** | +8.6, n = 279 |
| S-HN → Kimi | +41.7 | +37.0 | +4.7 | — |

### Baseline scale K = 50 / 100 (600 items)

| Arm | Joint | NO_CALL | Missed | Wrong | Cond. tool acc. |
|---|---:|---:|---:|---:|---:|
| S-conv | 73.5 | 81.1 | 2.6 | 25.5 | 73.4 |
| S-HN | 70.8 | 98.3 | 22.9 | 18.1 | 76.5 |
| G-uni | 72.8 | 97.8 | 17.4 | 20.5 | 75.2 |
| Kimi | **82.8** | 75.6 | 0.5 | 13.6 | 86.4 |

**S-conv → Kimi on tool items:**
- Δ correct-tool: +15.7.
- Call part: +2.6.
- **Discrimination part: +13.1 [+8.8, +17.6].**

**The frontier-model gap is mainly Decision 2 (which tool),** not when to call.

## 8. Exploratory: a two-stage composite from existing predictions (no training)

**Construction:**
- **Decision 1:** the S-HN call score s ≥ τ, with τ maximising **dev** joint accuracy (τ = −0.74).
- **Decision 2:** the S-conv greedy tool (fallback: the S-HN tool).

**Results on eval:**

| Measure | Value |
|---|---:|
| Joint | 73.5 |
| Correct-tool | 77.6 |
| NO_CALL | 61.2 |
| Call rate | 78.7 |

**Paired differences:**

| Comparison | Δ (pp) [95% CI] |
|---|---|
| vs S-HN | +1.6 [+0.0, +3.2] |
| vs G-uni | +1.1 [−0.2, +2.3] |
| vs S-conv | +9.0 [+6.6, +11.4] |

**How to read it:**
- **Status:** post-hoc, on an inspected set, and from a single dev-chosen τ.
- **Why the gain is small:** the selector adds almost nothing (S-conv and S-HN discriminate equally on common items).
- **What it mostly shows:** a different operating point, above the S-HN / GRPO downward curve at about 61% NO_CALL.
- **It is not evidence of a decoupled-training benefit.**

## 9. Answers

1. **Does post-training mainly change call propensity?**
   - **GRPO from S-HN:** yes, entirely. The tool-item gain is 98% call behaviour, AUROC is unchanged, and calibration reproduces it.
   - **Hard-negative SFT:** no, not only. It sharply improves the ranking quality of the call decision (AUROC +0.26 vs the matched control) and moves the threshold to a conservative point.
2. **Does any method improve actual tool discrimination?**
   - **Original SFT over base:** yes (+12.4 pp discrimination part; +13.9 on the common subset).
   - **Hard negatives over the matched control:** a little (+2.1), mainly on semantic-hard items.
   - **Against original SFT:** neither hard negatives nor GRPO improve discrimination.
3. **Candidate-set size:** degrades both decisions. Call AUROC drops by 0.17–0.18 and the wrong-tool rate doubles from K = 5 to 100. The frontier-model gap at K = 50 / 100 is mainly discrimination.
4. **Can calibration alone explain the gains?**
   - **GRPO:** yes, downward-exact.
   - **Hard-negative SFT vs S-conv / S-ctrl:** no, downward.
   - **Upward** (could S-HN reach S-conv's tool accuracy by calling more?): unresolved without N7-B.

## 10. Limitations

- **One seed per arm.**
- **N2 eval already inspected.** Rule-derived labels; 16% flagged, not relabelled.
- **First-token call score:**
  - It is an approximation: top-20 truncation, prefix splitting for multi-token names, and floor effects for the base model.
  - A model with a better score could still look worse here.
- **Threshold uncertainty:** dev-fitted thresholds are held fixed in the bootstrap, so their uncertainty is not propagated.
- **Selection bias:** common-subset comparisons remain conditioned on both models calling.
- **Composite:** exploratory and post-hoc.
