# Paper 1 — manuscript evidence update (claim-to-evidence table)

**Decision:** D-091.

**Versions:**
- **v0.1:** the original draft, `paper1-post-training/manuscript/archive/paper1_draft_v0.1_2026-12-25.md`, kept unchanged.
- **v0.2:** the versioned update, `paper1-post-training/manuscript/paper1_research_update_v0.2_2026-12-26.md` (an outline of revised framing and results, not a submission draft).

**Rules:**
- **Ready for submission:** no. The supported contributions are empirical and evaluative; there is no algorithmic novelty.
- **Confirmatory status:** N-series results on the inspected N2 eval are diagnostic. Confirmatory statements need N2-confirm2 (built, unevaluated).
- **What not to claim:** that GRPO is universally ineffective, formal equivalence beyond the registered TOST results, or novelty.

## Claim-to-evidence table

| # | Claim (as it may be written) | Evidence | Strength | Caveats |
|---|---|---|---|---|
| 1 | Ordinary SFT substantially improves single-decision tool routing of a 1.5B model | sealed test +9.75 pp (D-076); 3-seed confirm 97.3 ± 0.5 vs base 90.2 (D-079); N2 eval forced-choice discrimination +16.2 pp [+14.1, +18.5] over base (N7-B) | **Strong** (sealed / replicated for D-076 / D-079) | one model family for the main results |
| 2 | Under the tested recipes, GRPO improves some joint metrics over the base but does not outperform SFT | GRPO 94.4 ± 0.6 vs SFT 97.3 ± 0.5 (D-079); SFT ahead at matched GPU time +3.1 pp (PT_R3); SFT → GRPO within ±1 pp of SFT (TOST, D-079); N4 GRPO from S-HN +0.9–1.0 joint (D-088) | **Strong** for "not better than SFT" under these recipes | tested recipes only (binary reward, LoRA, ≤ 75–150 steps); not a statement about GRPO in general |
| 3 | The observed GRPO gains are largely explained by changed call propensity | N7-A: 98% of GRPO's tool-item gain is call behaviour; call AUROC −0.003; S-HN start calibrated to G-uni's call rate: +0.1 [−0.5, +0.7]; N7-B forced choice G-uni − start +0.3 [−0.1, +0.7] | **Strong (diagnostic)** for the N4 arms | inspected eval; first-token score; N4 arms (GRPO from S-HN) only; the earlier GRPO-from-base arm was not decomposed |
| 4 | Increasing the effective GRPO learning signal did not improve final accuracy | dynamic sampling: mixed groups 91% vs 53%, non-zero advantages per GPU-minute +37%, joint −0.1 [−0.8, +0.6] vs uniform; anchoring +0.0 (D-088) | **Moderate** (1 seed, registered pilot) | 30-min budgets; the dyn arm ran fewer steps |
| 5 | Hard-negative SFT substantially improves call detection | call AUROC 0.870 [0.844, 0.897] vs 0.612 matched control and 0.659 original SFT; AUPRC 0.949 vs 0.835; dominant risk–coverage (N7-A / N7-B) | **Strong (diagnostic)** | first-token score; rule-derived NO_CALL labels |
| 6 | Better call detection does not imply better tool discrimination | forced choice S-HN − S-conv −0.7 [−2.1, +0.9]; S-HN at S-conv's call rate = S-conv (R1); greedy conditional accuracy was selection-biased | **Strong (diagnostic)** | forced choice ≠ deployed behaviour |
| 7 | Large candidate sets remain a major challenge for small models | forced choice 89.6 → 75.8% (S-conv), 80.7 → 52.4% (base) from K = 5 to 100; call AUROC 0.95 → 0.77; within-K: distractor density is the main association (86 → 65% at K = 100); Baseline scale K = 100: SFT 71.9 vs Kimi 82.3 (D-083) | **Strong** (degradation); **associational** (mechanism) | factors co-vary; labels unverified |
| 8 | Kimi K3.1 keeps a substantial advantage in difficult tool discrimination | identical items: hard 90.7 vs 77.7 (S-conv); scale K = 100 82.3 vs 71.7; decomposition: discrimination part +13.1 [+8.8, +17.6] (scale) and +8.0 (hard) | **Strong** on identical items | one frontier model; existing predictions; no N2-eval Kimi run |
| 9 | Calibration-only baselines are necessary to interpret post-training gains | calibration reproduces GRPO's gain but not hard-negative SFT's; calibrated S-conv stays 8.3 pp below calibrated S-HN; the composite router adds only +0.4 pp over calibrated single models (R3 fails) | **Strong (diagnostic; methodological recommendation)** | — |
| 10 | Composing separate call-detection and tool-selection models gives no measurable benefit here | R3: +0.4 [−0.1, +1.0]; user-specified pair +0.4 [−0.8, +1.5]; about 2× inference | **Moderate** (dev-frozen, inspected eval) | frozen models only; trained decoupling untested |
| 11 | Small SFT routers match a frontier model on standard routing at much lower cost | 97.3 vs 97.1 (+0.2 [−0.7, +1.1]) paired (D-082); about 480–500× lower cost (PT_F4) | **Strong** (non-inferiority on the primary composite) | cost assumptions stated in PT_F4 |

## Claims that must NOT be made

| Not supported | Why |
|---|---|
| GRPO is ineffective for tool use in general | only the tested recipes and budgets |
| Difficulty-aware GRPO / decision decoupling is a novel method | NO-GO (D-088, D-091); components are published |
| Hard-negative SFT improves tool selection | R2: no forced-choice gain over S-conv |
| Confirmatory N-series results | the N2 eval was inspected; confirm2 is unevaluated |
| Equivalence of S-HN and GRPO arms | not tested with TOST; "no detected difference" only |

## Suggested structure for the next draft (only after review)

1. **Ordinary SFT is the effective post-training step** for small routers. RL variants (uniform, dynamic sampling, anchoring) add no discrimination.
2. **Evaluation methodology:**
   - decompose routing into call detection and tool discrimination;
   - report forced-choice accuracy and call AUROC;
   - compare at matched call rates with dev-fitted calibration;
   - use paired transitions.
3. **Hard negatives** teach the call decision, not discrimination.
4. **Large candidate sets:** distractor density drives the discrimination gap; frontier models retain the advantage.
5. **Limitations and negative results:** N3–N7.
