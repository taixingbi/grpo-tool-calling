# Paper 1 — N5: research decision after the N3 / N4 pilot window

**Decision:** D-086.

**Gates:** pre-registered in `reports/PT_N1_method_proposal.md`, unchanged. The operational mapping was fixed in `pt_n_analyze.py` before the freeze.

## Gate status

| Gate | Requires | Status |
|---|---|---|
| G1–G5 (GRPO vs strongest matched SFT) | an N4 GRPO arm | **not evaluable**: no GRPO arm ran (OOM) |
| Data effect: hard negatives vs matched control | S-HN − S-ctrl on difficult routing, CI > 0 | **mixed**. Overall +10.7 [+7.9, +13.7] and K = 50 / 100 +10.3, but **tool items −3.7 [−6.0, −1.5]**. The gain is an abstention (NO_CALL) shift, with more missed calls (+7.2 pp) and slightly fewer wrong tools (−3.2 pp) |
| No degradation | standard routing / NO_CALL | **failed for tool selection**. S-HN tool accuracy is below S-conv (−10.4 pp) and S-ctrl. On the earlier Paper 1 hard items S-HN drops to 49.0% (S-conv 77.7) |
| Generalisation | unseen tools / families Δ ≥ 0 | **failed** vs S-ctrl (−5.5 / −6.7 pp) |

## Answers

1. **Does hard-negative SFT improve difficult routing?**
   - **Not in tool selection.** It improves NO_CALL decisions under plausible distractors dramatically (13–20% → 74%) and lowers the wrong-tool rate a little (−3.2 pp), but misses more calls.
   - **Net effect:** tool-item accuracy falls (−3.7 pp vs control), and transfer to the earlier hard benchmark is negative.
2. **Does curriculum SFT add value?** **No.** −14.6 pp overall; NO_CALL collapses (3.7%). The ordering is confounded with the label (NO_CALL before tool items within each K), so this is evidence against *this* curriculum, not curricula in general.
3–6. **GRPO questions** (conventional GRPO on S-HN, dynamic sampling, anchoring, signal → accuracy): **unanswered.** The arms did not run. The only signal measurement is one step (5 / 8 informative groups on the hard-negative pool vs about 1 / 8 on the old pool).
7. **K = 50 / 100:**
   - **N2 eval:** S-HN is best at K = 100 (61.3%) but mainly via NO_CALL.
   - **Earlier identical items:** no arm beats S-conv (71.7% at K = 100; Kimi 82.3%).
   - **Kimi gaps:** unchanged.
8. **Remaining semantic confusion:**
   - **Near misses persist:** errors still fall on the most gold-like distractor more often than chance (S-HN rank-1 share 37% at K = 5).
   - **At K = 100:** errors are diffuse.
   - **Labels:** 16% of eval items have a distractor at cosine 0.80–0.88 to the gold. Accuracy on them is 59% vs 74% unflagged for S-HN, consistent with genuine ambiguity, unverified.
9. **Credible path to novelty:** not yet. Every mechanism tested so far is known. One new observation, the strong over-calling of every conventionally trained router when plausible but unsuitable tools are present (NO_CALL ≤ 20%), and its trade-off with missed calls under hard-negative training, is a reproducible finding. It is not a method contribution.

## Recommendation: **CONDITIONAL GO** for completing the registered N4 pilot only; **NO-GO for larger-scale experiments**

**What does not justify scaling:**
- **Hard-negative SFT alone:** it trades tool accuracy for abstention, and it degrades held-out generalisation and the earlier hard benchmark.
- **The GRPO hypotheses (H2–H4):** still untested.

**The single minimum next experiment:** rerun the three registered GRPO arms (uniform, dynamic sampling, anchoring) from the frozen S-HN step-248 checkpoint.
- **Memory fix:** `gen_chunk` 16 and expandable segments.
- **Logging:** all-correct / all-wrong / mixed counts.
- **Evaluation:** on **dev** for selection. The **current sealed N2 eval may be used once** for these registered arms, since it was planned for them. Any new method cycle needs a fresh confirmation set.

**Not started:** no training, annotation, Bedrock calls, manuscript work or Paper 2 without approval.
