# P4 — Regression analysis (general capability and BFCL)

**Setup.**
- All six models were evaluated in the same window (w6), greedy, on the Phase 3 general suite and on BFCL v4.
- BFCL single-turn uses the dev split (300 entries, official scorer `scripts/official_bfcl_score.py --verify-data`). BFCL multi-turn uses the 800 entries (Phase 3 checker, safe executor).
- **Paired statistics:** exact McNemar, with a bootstrap CI for single items. BFCL multi-turn uses a scenario-cluster bootstrap, since its 4 variants per scenario are correlated.
- **Material-regression thresholds (D-045),** for each selected checkpoint against its own starting checkpoint:
  - GSM8K −3 pp with p < 0.05;
  - IFEval or NQ-Open −5 pp;
  - BFCL single-turn −3 pp;
  - BFCL multi-turn −2 pp.
- Machine-readable results: `results/P4_comparison.json` (`general`, `bfcl_single_turn_dev`, `bfcl_multi_turn`, `regression_flags`).

## 1. Accuracy (window 6)

| model | GSM8K (200) | IFEval strict (150) | NQ-Open (200) | GSM + tools (50) | NQ + tools (100) | BFCL ST dev (300) | BFCL MT (800) |
|---|---|---|---|---|---|---|---|
| Base | 81.5 | 43.3 | 16.0 | 54.0 | 17.0 | 71.3 | 3.6 |
| E2 | 74.5 | 40.0 | 18.5 | 44.0 | 16.0 | 76.7 | 4.9 |
| C c040 | 82.5 | 42.0 | 17.0 | 58.0 | 15.0 | 70.7 | 3.9 |
| D d020 | 76.0 | 40.7 | 18.0 | 42.0 | 16.0 | 74.3 | 5.4 |
| E | 73.5 | 40.7 | 16.0 | **0.0** | 11.0 | **52.3** | **0.6** |
| F f030 | 74.0 | 42.7 | 16.0 | **0.0** | 15.0 | **53.3** | **0.9** |

The Phase 3 references reproduce. Phase 3 measured Base / E2 at GSM8K 82.5 / 75.5, IFEval 41.3 / 38.7 and BFCL MT 3.5 / 4.9; in this window they are 81.5 / 74.5, 43.3 / 40.0 and 3.6 / 4.9.

## 2. Each arm vs its starting checkpoint (the D-045 test)

Δ is in pp, with fixed / broken items and the p-value.

| arm | GSM8K | IFEval | NQ-Open | BFCL ST | BFCL MT [scenario CI] | material? |
|---|---|---|---|---|---|---|
| C: Base → c040 | +1.0 (5/3, p 0.73) | −1.3 (2/4, p 0.69) | +1.0 (2/0) | −0.7 (0/2, p 0.5) | +0.25 [0.0, +0.6] | **no** |
| D: E2 → d020 | +1.5 (8/5, p 0.58) | +0.7 (3/2) | −0.5 (0/1) | −2.3 (0/7, **p 0.016**) | +0.5 [+0.1, +1.0] | **no** (BFCL ST within −3) |
| E: E2 → E | −1.0 (12/14) | +0.7 (11/10) | −2.5 (3/8, p 0.23) | **−24.3** (9/82, p 7e-16) | **−4.25** [−6.9, −1.9] | **YES** |
| F: E → f030 | +0.5 (8/7) | +2.0 (4/1) | 0.0 | +1.0 (9/6, p 0.61) | +0.25 [−0.25, +0.75] | **no** |

- **GRPO caused no material regression in any arm.** On GSM8K, IFEval and NQ-Open every GRPO arm is within ±2 pp of its start, with no significant change.
- **D's −2.3 pp on BFCL single-turn** is small but consistent: 0 fixed, 7 broken, p = 0.016. It is mainly irrelevance errors (calling a tool when none fits), which rise from 23 to 28. That is the BFCL counterpart of D's lower refusal rate. It sits inside the pre-registered −3 pp, so it is not material, but it is a real and directional effect.
- **Execution SFT (E) is a material regression:**
  - BFCL single-turn −24.3 pp: irrelevance errors 23 → 78, plus `missing_optional` errors. E calls a tool for almost everything and drops optional arguments.
  - BFCL multi-turn falls from 4.9 to 0.6%, with every variant ≤ 1.5%.
  - The tool-available GSM8K variant collapses from 44 to 0%. E (and F) call a tool on **100%** of those 50 math prompts, against 12–16% for Base/E2, and therefore never answer directly.
  - Plain GSM8K, IFEval and NQ, with no tools in the prompt, are unaffected: the damage is confined to contexts where tools are offered.

## 3. Each trained model vs Base

| comparison | GSM8K | IFEval | NQ-Open | BFCL ST | BFCL MT |
|---|---|---|---|---|---|
| Base → E2 (Phase 2 SFT) | −7.0 (p 0.016) | −3.3 | +2.5 | +5.3 (p 0.017) | +1.25 [+0.4, +2.3] |
| Base → c040 | +1.0 | −1.3 | +1.0 | −0.7 | +0.25 |
| Base → d020 | −5.5 (p 0.071) | −2.7 | +2.0 | +3.0 (p 0.22) | +1.75 [+0.9, +2.9] |
| Base → E | −8.0 (p 0.007) | −2.7 | 0.0 | −19.0 (p < 1e-10) | −3.0 [−5.1, −1.1] |
| Base → f030 | −7.5 (p 0.014) | −0.7 | 0.0 | −18.0 (p < 1e-10) | −2.75 [−4.6, −1.1] |

- **E2's GSM8K deficit** (−7.0 pp, reproduced from Phase 3) is inherited by every E2-derived model. GRPO neither causes nor repairs it: d020 is −5.5 against Base, +1.5 against E2.
- **d020 is the only model better than Base on both BFCL benchmarks** (single-turn +3.0, multi-turn +1.75 pp with a scenario CI excluding 0) and on the environment holdouts (+2.2, n.s.). Its cost is the inherited GSM8K deficit.
- **c040 is the closest to Base everywhere.** That is consistent with its small KL from Base (0.003 per token at step 40) and with its unchanged holdout success.

## 4. Conclusions for scaling

1. GRPO with R3 at this scale is safe for general capability. A longer run should still monitor BFCL irrelevance errors (D's drift) and GSM8K.
2. Execution SFT on environment-only demonstrations is not safe as built. Before reuse, the demonstration set needs:
   - no-tool and irrelevance examples (answer directly when tools are offered but unnecessary);
   - optional-argument coverage;
   - a replay share of general and BFCL-style data.

   F shows that 40 GRPO steps do not repair this. F recovers only +1.0 pp on BFCL single-turn and nothing on tools_gsm, and its unnecessary-call rate on the environment's no-tool tasks is still 88% on the holdouts. A likely cause: no-tool tasks are only 2 of the 24 training-pool families (80 of 960 tasks, in curriculum stage 1 and later replay), so the R3 penalty for an unnecessary call is rarely exercised.
3. These tests are pilot-sized (150–300 items, one seed). The flags above are pre-registered decisions, not precise effect sizes.
