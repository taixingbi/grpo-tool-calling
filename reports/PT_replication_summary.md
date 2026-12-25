# Paper 1 — Replication session summary (D-078 / D-079)

**Scope:** single-decision tool routing (request + candidate names / descriptions → NO_CALL or one Tool ID); Qwen2.5-1.5B-Instruct with LoRA.

**Freeze:** `results/PT_R_freeze_r1.json`.

**Aggregates:** `results/PT_replication_comparison.json`.

## Completed vs not run

| Item | Status |
|---|---|
| PT-R1 integrity, fresh sealed confirm split (1,688), audit, protocol | **done** (commit before training) |
| PT-R2 seeds 43 / 44 for SFT and GRPO from base (with seed 42 = 3 seeds each) | **done** |
| PT-R3 compute-matched and exposure-matched comparisons | **done** (Qwen) |
| PT-R6 reward-signal analysis | **done** |
| PT-R7 tracks, aliases, keyword dependence, position (incl. arm D) | **done**; K-scaling **not run** |
| PT-R4 GRPO beyond 300 steps | **not run** (window R2 cancelled) |
| PT-R5 Granite 3.1 2B | **not run** (window R2 cancelled; selection and inputs only) |
| Arm D with more seeds | not run (one seed) |

## Main results (confirm, fresh and sealed; primary composite, 1,388 items)

| Method | Joint accuracy | Seeds |
|---|---|---|
| Frozen base | 90.2 | — |
| **SFT** | **97.3 ± 0.5** [96.7–97.7] | 3 |
| GRPO from base, 150 steps | 94.4 ± 0.6 [93.8–94.8] | 3 |
| GRPO from base, 300 steps | 95.5 | 1 |
| SFT → GRPO | 97.3 | 1 |
| SFT → GRPO, filtered pool | 97.4 | 1 |
| SFT on GRPO's exact 1,200 prompts | 95.4 | 1 |
| Frozen Qwen2.5-7B | 94.5 | — |

| Pre-registered test | Δ (pp) | 95% CI | Verdict |
|---|---:|---|---|
| Q1 SFT − base | +7.08 | [+5.69, +8.57] | PASS (every seed) |
| Q2 GRPO − base | +4.23 | [+3.15, +5.36] | PASS (every seed) |
| Q3 SFT − GRPO | +2.86 | [+1.95, +3.79] | PASS (every seed pair) |
| Q4 SFT − GRPO at matched GPU time (GRPO +17%) | +3.12 | [+2.16, +4.13] | PASS |
| Q5 SFT − GRPO at equal prompts | +0.72 | [−0.29, +1.73] | inconclusive; SFT used 9.5× less GPU time |
| Q6 (SFT → GRPO) − SFT | −0.43 | 90% CI [−0.79, −0.14] | equivalent within ±1 pp |

## Answers to the research questions

1. **Does SFT consistently outperform the frozen base?** Yes: every seed, confirm and test.
2. **Does GRPO consistently outperform the frozen base?** Yes: every seed, by a smaller margin.
3. **Does SFT outperform GRPO across seeds?** Yes: every seed pair, +2.4 to +4.1 pp.
4. **Does the advantage remain under matched compute?** Yes: +3.1 pp, with GRPO given slightly more GPU time.
   - **At equal prompt exposure:** the difference is small and unresolved (+0.7 pp).
   - **Interpretation:** SFT's advantage is mostly efficiency (labels vs sampled rollouts) and data reach.
5. **Can longer GRPO close the gap?** Not shown.
   - **Measured:** by 300 steps the gap is 1.8 pp (confirm) and 3.2 pp (dev), and it is still closing slowly.
   - **Signal:** informative groups are nearly exhausted (7.6%).
   - **Not tested:** beyond 300 steps.
6. **Does GRPO after SFT add meaningful improvement?** No.
   - **D vs SFT:** equivalent within ±1 pp; point estimate −0.4.
   - **Filtered pool (D2):** the same picture.
   - **Mechanism (PT-R6):** saturation, plus errors in item types the pool lacks.
7. **Do the findings replicate on another model family?** **Unknown:** the Granite runs were not executed.
8. **Does post-training improve genuinely unseen functionality?**
   - **Test:** yes, by +6–7 pp for SFT and GRPO on 165 items.
   - **Confirm:** not resolved (n = 114, CIs include 0).
   - **The larger effect:** non-keyword routing (hard: SFT +20 pp, GRPO +7 pp).
9. **Does post-training reduce position bias?**
   - **SFT and SFT → GRPO:** yes; the bias is eliminated (from a 21–23 pp gap to −1 to 0 pp).
   - **GRPO from base:** reduces it by about two thirds.
10. **Limitations:** see [PT_limitations.md](PT_limitations.md):
    - **Labels:** no human labels; the hard and NO_CALL labels are provisional.
    - **Shortcut:** a strong lexical shortcut on the ordinary tracks.
    - **Generality:** one model family, one GRPO recipe.
    - **Seeds:** few seeds for D and C-ext.
    - **Confirm composition:** a small family track on confirm.

## Recommendation for Paper 1 manuscript preparation

**CONDITIONAL GO.** The Qwen evidence for "SFT > GRPO > base, and GRPO after SFT adds nothing" is replicated across seeds and confirmed on a fresh sealed split.

**Conditions before submission:**
- a second model family;
- human verification of the hard and NO_CALL labels;
- the frontier-model comparison requested in the research-priority update (D-079), which decides whether the accuracy-focused framing remains meaningful.
