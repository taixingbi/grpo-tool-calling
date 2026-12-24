# P4-D — Training results: GRPO and Execution SFT arms

**Setup.**
- **Model:** Qwen2.5-1.5B-Instruct.
- **GRPO:** genuine multi-turn GRPO (P4-C) with reward R3 (P4-A), on LoRA r16, lr 2e-5 (D-046), G = 8, 4 tasks/step, 40 steps, the 5-stage curriculum and seed 42.
- **Execution SFT:** 200 execution-verified demonstrations from P4 training-pool templates, 25 steps (P4-B).
- **Selection:** checkpoint selection on dev only (D-045/D-047).
- **Final evaluation:** all six models in **one window (w6)**, so every comparison below is same-window and paired. The holdouts were evaluated **once**, after selection.
- **Pre-registered criteria and thresholds:** D-045.

| arm | start | training | selected |
|---|---|---|---|
| A | Base | none | — |
| B | E2 (Phase 2 SFT) | none | — |
| C | Base | GRPO 40 steps | c040 |
| D | E2 | GRPO 40 steps | d020 |
| E | E2 | Execution SFT 25 steps | E |
| F | E | GRPO 40 steps | f030 |

All arms share the same budget per type: 40 GRPO steps × 32 episodes = 1,280 episodes, and 200 demonstrations × 2 epochs.

## 1. Primary metric: task success (window 6)

| model | dev (192) | pooled holdouts (402) | holdout_id (192) | unseen family (120) | unseen tool (90) |
|---|---|---|---|---|---|
| A Base | 44.3 | 36.6 | 46.9 | 30.8 | 22.2 |
| B E2 | 51.0 | 32.3 | 37.5 | 30.0 | 24.4 |
| C c040 | 53.6 | 37.6 | 45.8 | 34.2 | 24.4 |
| **D d020** | **58.9** | **38.8** | 46.4 | 25.8 | **40.0** |
| E | 44.8 | 30.9 | 37.0 | 25.8 | 24.4 |
| F f030 | 51.6 | 33.3 | 40.1 | 30.8 | 22.2 |

Each trained checkpoint against its start. Δ is in pp. The CI is the template-cluster bootstrap 95%; p is exact McNemar.

| comparison | dev Δ [cluster CI] p | pooled holdouts Δ [cluster CI] p |
|---|---|---|
| C: Base → c040 | +9.4 [+1.6, +19.3] 0.0005 | **+1.0 [−4.0, +4.8] 0.56** |
| D: E2 → d020 | +7.8 [+0.5, +18.2] 0.0003 | **+6.5 [+0.5, +12.9] < 0.001** |
| E: E2 → E | −6.3 [−23.4, +9.4] 0.11 | −1.5 [−15.1, +12.1] 0.69 |
| F: E → f030 | +6.8 [0.0, +14.6] 0.002 | +2.5 [−1.3, +6.6] 0.13 |

Each trained checkpoint against Base:

| comparison | dev Δ [cluster CI] | pooled holdouts Δ [cluster CI] p |
|---|---|---|
| Base → E2 | +6.8 [−6.3, +20.3] | −4.2 [−12.0, +3.3] 0.046 (reproduces Phase 3: −5.2) |
| Base → c040 | +9.4 [+1.6, +19.3] | +1.0 [−4.0, +4.8] 0.56 |
| Base → d020 | +14.6 [−0.5, +30.7] | +2.2 [−5.7, +9.5] 0.29 |
| Base → E | +0.5 | −5.7 [−18.8, +7.2] 0.07 |
| Base → f030 | +7.3 | −3.2 [−15.3, +8.7] 0.29 |

**Reading.**
- **Arm D (E2 + GRPO)** is the only arm whose gain over its start transfers to the holdouts: +6.5 pp, with a cluster CI that excludes 0.
  - It recovers E2's Phase 3 holdout deficit: 32.3 → 38.8%, now +2.2 pp over Base, not significant.
  - Almost all of the holdout gain is on the **unseen-tool** split: 24.4 → 40.0%, which is 22 → 36 of the 90 X-family tasks. The gain is in X1 timezone answer (10 → 18 of 30) and X2 timezone event (11 → 17 of 30), single tools never seen in training; X3 reference combo, the multi-step one, stays at 1/30.
  - It loses 4 pp on unseen families, a small n (120).
- **Arm C (Base + GRPO):** a +9.4 pp dev gain that does **not** transfer (+1.0 pp on holdouts). Either GRPO from Base fit dev-like templates, or the dev gain was partly selection noise. Dev picked the best of 4 steps, and C's own steps ranged 43–55%.
- **Arm E (Execution SFT)** is neutral to negative on overall success. Arm F (E + GRPO) recovers +2.5 pp (n.s.) but stays below Base.
- The Phase 3 references reproduce: Base dev 44.3% vs 43.75% in P3, E2 holdouts 32.3% vs 32.1%. The same-window rerun is consistent with Phase 3.

## 2. Secondary metrics (pooled holdouts, 402)

| model | incorrect refusal | semantic args | invented filter | unnecessary call (no-tool) | unnecessary clarification | multi-step completion | transient recovery | unintended state | tool-call recall |
|---|---|---|---|---|---|---|---|---|---|
| Base | 6.6 | 92.1 | 26.0 | 33.3 | 23.3 | 18.0 | 0.0 | 0.5 | 88.0 |
| E2 | 33.1 | 93.3 | 15.8 | 8.3 | 13.2 | 16.4 | 0.0 | 0.0 | 73.9 |
| c040 | **3.4** | 93.6 | 30.0 | 41.7 | 15.9 | 18.0 | 0.0 | 0.5 | 91.5 |
| d020 | 19.1 | 92.0 | 19.7 | 8.3 | 13.5 | **21.3** | 0.0 | 1.0 | 86.5 |
| E | 2.9 | 74.4 | 16.6 | 95.8 | 0.0 | 9.8 | **24.2** | 9.0 | 100.0 |
| f030 | 6.6 | 76.1 | **4.9** | 87.5 | 0.0 | 10.7 | **27.3** | 9.4 | 100.0 |

Target families, holdout_id only (8 tasks each):

| model | C1 search → get | C2 retrieve → calculate | G1 transient retry | G6 timeout retry |
|---|---|---|---|---|
| Base, E2, c040, d020 | 0 | 0 | 0 | 0 |
| E | **6** | 0 | **8** | **5** |
| f030 | **4** | 0 | **8** | **4** |

- **Refusals:** D cuts E2's incorrect refusals from 33.1% to 19.1%, but they stay well above Base (6.6%). The demonstrations (E/F) remove them almost entirely.
- **Semantic arguments:** unchanged by GRPO (92–94%). Execution SFT *lowers* it to 74–76%, and its invented-filter rate is low only because it often calls without optional arguments.
- **Multi-step and recovery:** only the demonstration arms ever succeed on C1, G1 or G6. The transient-recovery rate rises from 0% to 24–27%, and holdout_id C1/G1/G6 go from 0/24 to 19/24 (E) or 16/24 (f030).
  - On dev the same arms solve C1/G1 0/16, because they stop one call short (P4_failure_analysis §2.2). Holdout templates differ, and there the dependent `get_email` happens.
- **The price of execution SFT:** unnecessary calls on no-tool tasks reach 96% for E and 88% for f030, unintended state changes reach 9%, and recall hits 100% because the arms call tools on everything. Category E (no-tool) holdout success falls from 15/16 (Base) to 0–1/16.
- **C2 (retrieve → calculate) stays at 0** for every model on every split.

## 3. Pre-registered pilot criteria (D-045, evaluated on dev, from D-047)

| arm | ≥ +5 pp | refusals ↓ | semantic args ≥ and filter ≤ | unnecessary-call rise ≤ 5 pp | C1/C2/G1/G6 > 0 | verdict |
|---|---|---|---|---|---|---|
| C | ✓ | ✗ | ✗ (filter ↑) | ✓ | ✗ | **fail** |
| D | ✓ | ✓ | ✗ (both slightly worse) | ✓ | ✗ | **fail** |
| E | ✗ | ✓ | ✗ | ✗ | ✓ | **fail** |
| F | ✓ | ✗ (0 → 1.8%) | ✓ | ✓ | ✓ (C2 1/8 dev) | **fail (4/5)** |

No arm passes the pilot as pre-registered. The holdout results, run once, add two things and change no verdict:
- D's gain is the only one that generalises.
- The demonstration arms' learning on the unreachable families is real (holdout_id 16–19 of 24 on C1/G1/G6). It comes with a large BFCL regression, though (§4).

Training reward is not used as evidence. Training success by curriculum stage is in P4_failure_analysis §2.1.

## 4. General capability and BFCL (regression, D-045 thresholds; details in P4_regression_analysis.md)

| model | GSM8K | IFEval | NQ-Open | BFCL single-turn dev (300) | BFCL multi-turn (800) |
|---|---|---|---|---|---|
| Base | 81.5 | 43.3 | 16.0 | 71.3 | 3.6 |
| E2 | 74.5 | 40.0 | 18.5 | 76.7 | 4.9 |
| c040 | 82.5 | 42.0 | 17.0 | 70.7 | 3.9 |
| d020 | 76.0 | 40.7 | 18.0 | 74.3 | 5.4 |
| E | 73.5 | 40.7 | 16.0 | **52.3** | **0.6** |
| f030 | 74.0 | 42.7 | 16.0 | **53.3** | **0.9** |

Material regression against the arm's own start:
- **C:** none.
- **D:** none. BFCL single-turn −2.3 pp (p 0.016) stays inside the −3 pp threshold; BFCL multi-turn is +0.5.
- **E:** **yes.** BFCL single-turn −24.3 pp and multi-turn −4.3 pp against E2.
- **F:** none against E, but it inherits E's BFCL collapse: −18.0 pp single-turn against Base.

GRPO itself caused no general-capability regression in any arm, and GSM8K moved +0.5 to +1.5 pp. E2's GSM8K deficit against Base (−7.0 pp) comes from Phase 2 SFT and is unchanged by GRPO.

## 5. Hypotheses

| hypothesis | result |
|---|---|
| GRPO improves executable task success over its start | **Partly.** Yes on dev for C, D and F. On the holdouts only D (+6.5 pp, CI excludes 0); C +1.0 and F +2.5 are n.s. |
| GRPO reduces incorrect refusals | **D: yes** (33 → 19% on holdouts). C: no change in substance (6.6 → 3.4% holdouts, 3.6 → 6.5% dev). The demonstrations do far more. |
| GRPO improves semantic arguments | **No.** Flat within ±1.5 pp. |
| GRPO enables dependent multi-step calls | **No.** 0 successes on C1/C2 in training and evaluation for C and D. Only the demonstrations make C1 reachable; C2 is never solved. |
| GRPO improves transient-failure recovery | **Not by itself.** 0 for C and D. E learns retry from the demonstrations (24%), and F keeps it (27%). |
| General capability is preserved | **Yes for GRPO** (no material regression in C, D or F against their starts). **No for Execution SFT** (BFCL −24 pp). |
| E2 is a better starting checkpoint than Base | **Only for GRPO arm D, and then on unseen tools.** E2 starts lower on the holdouts but gains most. This was tested, not assumed. |

## 6. Limitations

- **Pilot scale:** 40 steps and 1,280 episodes per arm, one seed (42), one learning rate (2e-5). Arms C and D differ in KL travelled: 0.003 vs 0.021 per token at step 40.
- **Selection noise:** dev both chose the checkpoint and measured it. C's non-transfer is the warning.
- **Sample sizes:** 8 tasks per family per split, and 16–24 tasks per category on dev, so family-level effects have wide CIs.
- **Curriculum imbalance:** C1 had only 24 training episodes per arm.
- **Demonstration data:** the demos come only from P4 environment templates. Arm E had no general or BFCL-style data mixed in, which likely caused its over-calling and BFCL regression.
- **Reward:** R3 barely penalises invented optional filters or answers that copy an intermediate id.

## 7. Recommendation and scaling decision

**Scaling decision: NO-GO** for scaling GRPO as configured (longer runs, larger G, 7B). Reasons:
- No arm met the pre-registered pilot criteria.
- The one transferable gain (D, +6.5 pp holdouts) comes with no progress on dependent multi-step calls or recovery, the brief's main targets.
- Partial-progress shaping gave GRPO variance but no successes to reinforce on those families. More steps of the same recipe are unlikely to change that.

**Recommended next strategy** (a bounded follow-up pilot, not Phase 5; each step pre-registered on dev like D-045):
1. **Start from E2 + GRPO (the arm-D recipe)** as the base recipe. It is the only one that generalised without material regression.
2. **Make the hard families reachable without wrecking tool restraint.** Build a revised execution-SFT set from training templates:
   - the 200 multi-step / retry demonstrations;
   - no-tool and irrelevance demonstrations (answer directly when tools are offered but not needed);
   - optional-argument coverage;
   - a replay share of E2's Phase 2 mixture.

   Gate it on BFCL single-turn dev (≤ −3 pp vs E2) **before** any GRPO.
3. **Then run GRPO on the revised SFT checkpoint**, with:
   - a curriculum that gives C1 and the no-tool families more weight;
   - R3 extended with two calibrated terms:
     - a penalty for invented optional filters;
     - no credit for a final answer that copies an intermediate id instead of the requested field.

   Re-run the P4-A ordering checks before training.
4. **Evaluation:** keep the single-window, run-once holdout protocol. Report C2 separately: it was never solved, and may need demonstrations of the calculate step itself.

If step 2 cannot keep BFCL within the threshold, the evidence favours stopping execution-SFT work and reporting GRPO from E2 (arm D) as the Phase 4 outcome.
