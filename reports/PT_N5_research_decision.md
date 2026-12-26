# Paper 1 — N5: research decision after the completed N3 / N4 pilot

**Decisions:** D-086 (SFT arms) and D-087 / D-088 (GRPO arms).

**Gates:** pre-registered in `reports/PT_N1_method_proposal.md`, unchanged. The operational mapping (fixed before the D-086 freeze) is reused in `pt_n4g_analyze.py`.

**Evaluation status:** the N2 eval had been inspected in D-086, so these are **pilot results, not confirmatory**.

## Gate status (primary: the best GRPO arm by dev = G-anchor, step 25, vs its S-HN start)

| Gate | Criterion | Result | Status |
|---|---|---|---|
| G1 difficult routing | tool items ≥ +3 pp, CI > 0 | +4.0 [+3.1, +4.9] | **pass**, but the gain is a call-threshold shift (selection when both call: +0.2 [−0.1, +0.6], post-hoc) |
| G2 large K | K = 50 + 100, CI > 0 | +0.8 [−0.8, +2.3] | **fail** |
| G3 no degradation | NO_CALL track and K = 5 seen: lower bound > −1 pp | NO_CALL **−8.1 [−10.5, −6.0]**; K = 5 seen +2.7 [+0.7, +5.3] | **fail** |
| G4 signal use | trained mixed-group ratio > G-uni | 64.4% vs 52.5% (dyn 90.9%) | **pass, by construction** (anchoring and dynamic sampling create or select mixed groups) |
| G5 generalisation | unseen tool / family: Δ ≥ 0, lower bound > −2 pp | +3.7 [+2.3, +5.3] / +4.5 [+2.9, +6.3] | **pass** |

**Registered rule outcome:**
- **G2 and G3 fail,** so no GRPO configuration qualifies for replication.
- **The difficulty-aware variants add nothing over uniform GRPO:** G-anchor − G-uni = +0.0 [−0.3, +0.4]; G-dyn − G-uni = −0.1 [−0.8, +0.6].
- **Per §3 of the proposal:** "If GRPO variants do not beat S-HN: report the negative result with the signal diagnostics. Do not add more steps."

## Answers

1. **Does hard-negative SFT improve difficult routing?** No for tool selection. It is an abstention shift: tool items −3.7 [−6.0, −1.5] vs the matched control; NO_CALL 73.9 vs 19.7 (D-086).
2. **Does curriculum SFT add value?** No (−14.6 pp; confounded by label order).
3. **Does conventional GRPO improve hard-negative SFT?** Only by moving the call threshold. Overall +0.9 [−0.0, +1.9]; correct-tool +3.9 [+3.0, +4.8]; NO_CALL −8.0 [−10.3, −6.0]. Selection accuracy when both models call is unchanged (+0.1 [−0.1, +0.3]).
4. **Does dynamic sampling beat conventional GRPO?** No. Joint −0.1 [−0.8, +0.6]. It moves less along the trade-off (tool −1.2, NO_CALL +3.3) and uses 2× rollouts. It gives +37% useful signal per GPU-minute with no accuracy benefit.
5. **Does label anchoring beat conventional GRPO?** No. It is indistinguishable (+0.0 [−0.3, +0.4]; every track within ±0.8 pp). Only 56 groups (9.5%) were anchored. A supervision-matched control is proposed but unneeded unless an effect appears.
6. **Does better signal use translate into better generalisation?** No beyond the threshold effect. The unseen-tool / family gains (+3.6 / +4.4 for G-uni) have the same size as the seen-tool gain and come from fewer missed calls.
7. **What happens at K = 50 / 100?**
   - **N2 eval:** joint gains are about 0 (+0.0 to +0.8, CIs include 0). Tool items +3–5 pp, NO_CALL lower.
   - **Earlier identical items:** GRPO reaches 71.0–71.3 at K = 100 (S-conv 71.7; Kimi 82.3).
   - **Kimi gaps:** not narrowed.
8. **What explains the remaining confusion?**
   - **The call / no-call boundary:** the dominant movable error, which every training method so far trades back and forth.
   - **Near-miss selection errors at small K:** unchanged by GRPO; 32–36% of wrong picks at K = 5 are the most gold-similar distractor.
   - **Diffuse errors at K = 100:** about 16–19% rank-1.
   - **Ambiguous labels:** GRPO's joint gain is concentrated on flagged items (58.8 → 61.7–63.3; unflagged 73.9 → 74.2–74.4).
9. **Is there a credible path to a novel contribution?**
   - **No difficulty-aware GRPO method contribution:** none of the components is novel, and none helps here. **Do not claim Difficulty-Aware GRPO is novel.**
   - **What remains is diagnostic and reproducible:** (a) small-model routers over-call with plausible distractors; (b) hard-negative SFT and GRPO mainly move the call threshold rather than improve selection; (c) aggregate "routing accuracy" hides this.
   - **What would make it a contribution:** confirmation on a fresh set, operating-point-matched comparisons and replication.
10. **What is the minimum next experiment?** None on GPU for the method line. The cheapest decisive step is analysis-only: an operating-point (call-rate)-matched comparison of all existing arms on dev, using only existing predictions. A fresh N2-confirm2 set is needed before any confirmatory statement. See [PT_N6_followup_plan.md](PT_N6_followup_plan.md).

## Recommendation: **NO-GO** for further difficulty-aware GRPO experiments and for larger-scale training

**Why:**
- **The gates:** the registered gates fail (G2, G3).
- **The variants:** dynamic sampling and anchoring give no benefit over uniform GRPO.
- **The mechanism:** the only GRPO effect is a call-threshold shift, which a calibrated threshold could plausibly reproduce without RL. That is unverified, because the routers emit no call scores.

**Optional, needs approval:** a **diagnostic paper path** (call-threshold trade-off), which requires a fresh confirmation set and operating-point-matched analysis. This is a change of research question, not a continuation of the method line.

**Not started:** no GPU training, annotation, Bedrock calls, manuscript work or Paper 2.
