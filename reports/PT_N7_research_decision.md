# Paper 1 — N7: research decision (decision-decoupling diagnostic study)

> **Status note (2026-12-26):** Superseded by D-091 (PT_N8_research_decision.md): the CONDITIONAL GO led to the approved N7-B window; registered criteria gave Outcome 1, NO-GO for decision decoupling. Kept unchanged below.

**Decision:** D-089.

**Scope:**
- **Done:** a CPU-only diagnostic (N7-A), a prepared inference protocol (N7-B), a literature review (N7-C) and proposals (N7-D).
- **Not done:** no GPU use, no node contact, no Bedrock calls, no annotation.

**Closed:** the difficulty-aware GRPO method line is closed as **NO-GO** (D-088). All results, gates, checkpoints and artifacts are preserved.

## Answers

1. **Does post-training mainly change call propensity?**
   - **GRPO from S-HN: entirely.**
     - 98% of its tool-item gain is call behaviour.
     - Call AUROC is unchanged (−0.003).
     - A dev-fitted threshold on GRPO reproduces its start to within ±1 pp: joint +0.1 [−0.5, +0.7], tool +0.0, NO_CALL +0.4.
   - **Hard-negative SFT: not only.**
     - It moves the threshold (call rate 86 → 68%) **and** ranks tool vs NO_CALL items much better: AUROC 0.870 vs 0.612 for the matched control, Δ +0.259 [+0.227, +0.293].
     - Calibrated down to S-HN's call rate, the control and original SFT are 12.4 and 9.7 pp worse.
2. **Does any method improve actual tool discrimination?**
   - **Original SFT over base:** yes (discrimination part +12.4 [+10.4, +14.5]; common-subset +13.9).
   - **Hard negatives over the matched control:** slightly (+2.1 [+1.1, +3.2]), concentrated on semantic-hard items (+3.4).
   - **Against original SFT:** **no** method improves discrimination (S-HN +0.6 [−0.7, +1.8]; GRPO +0.1).
3. **How does candidate-set size affect both decisions?** It degrades both.
   - **Decision 1:** call AUROC 0.95 → 0.77 (S-HN, K 5 → 100); unnecessary calls 10 → 46%.
   - **Decision 2:** wrong-tool rate 7 → 14%.
   - **Frontier gap:** Kimi's lead on identical items at K = 50 / 100 is mostly Decision 2 (discrimination part +13.1 [+8.8, +17.6]; call part +2.6).
4. **Could calibration alone explain the gains?**
   - **GRPO:** yes.
   - **Hard-negative SFT vs original / control SFT, downward:** no.
   - **Upward** (S-HN calling as often as S-conv): unresolved, because it needs forced-choice tools on declined items.
5. **Does decoupled post-training have a defensible research gap?**
   - **Narrowly.** The decomposition and the abstention trade-off are established (MetaTool, When2Call; concurrent Tools Inside-Out).
   - **Not found in a non-exhaustive search:** trained decoupled objectives for K = 5–100 routing compared with calibration-only baselines at matched call rates. Improving Decision 2 at large K is the unsolved part.
   - **What it would be:** an evaluation contribution plus, only if R3 passes, a method one.
6. **Matched-call-rate protocol:** PT_N7B.
   - **Requests:** forced-choice tool on all tool items (dev + eval) for 8 frozen checkpoints, plus sequence-level call scores on dev.
   - **Thresholds:** fitted on dev, both directions.
   - **Outputs:** precision–recall and risk–coverage curves, and forced-choice discrimination.
   - **Criteria:** R1–R4, pre-registered.
7. **GPU requirements:**
   - **Inference:** about 39k inference requests, no training.
   - **Downtime:** about 38–46 min of shared-7B downtime on gpu-node-1 (Tier 1 + dev Tier 2).
   - **Memory:** ≤ 22 GB (vLLM, 0.85 utilisation, 3 LoRA adapters per phase).
   - **Optional:** Tier 2 on eval adds 35–45 min.
8. **Statistical limitations and confounders:**
   - **Seeds:** one per arm.
   - **Evaluation set:** the N2 eval was already inspected, so everything is diagnostic.
   - **Call score:** first-token scores are an approximation (top-20 truncation, prefix splitting, base-model floor; scores drift with K).
   - **Selection bias:** common-subset comparisons remain conditioned on both models calling.
   - **Thresholds:** their uncertainty is not propagated.
   - **Labels:** rule-derived; 16% flagged, not relabelled.
   - **Composite:** the two-stage composite is post-hoc.
   - **Distribution:** N2 eval is 75% tool, which weights Decision 1 less than a balanced set would.

## Recommendation: **CONDITIONAL GO**

**Matched-call-rate inference (N7-B) is necessary and sufficient to resolve the hypothesis.**
- **GRPO:** the downward evidence already says calibration explains it (closed).
- **Hard-negative SFT:** calibration does not explain it downward.
- **The decisive open question:** whether S-HN's advantage survives in the upward direction and whether any arm differs in forced-choice discrimination. Both need about 40 minutes of inference.

**After N7-B:**
- **NO-GO:** if R1 holds and R2 / R3 fail (calibration plus S-HN's detector explain everything, and no arm differs in Decision 2). The study is then written up as an evaluation result.
- **GO for a decoupled-training pilot (N7-D):** only if R3 passes. It would be confirmed on a fresh N2-confirm2 set.

**Not started:** no GPU execution, training, Bedrock calls, annotation, manuscript changes or Paper 2. Waiting for approval of the N7-B window.
