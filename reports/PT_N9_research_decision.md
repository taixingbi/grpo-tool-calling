# Paper 1 — N9: research decision (preparation phase)

> **Status (D-093):** N9 is **PAUSED**. Neither Plan A nor Plan B is approved; nothing was trained. The criteria below are preserved unchanged. Reassessment after benchmark standardization: [PT_N9_reassessment.md](PT_N9_reassessment.md) (N9 not justified at this stage).

**Decision:** D-092.

**Date:** 2026-12-26.

**Scope:** CPU-only preparation. No GPU, no node contact, no Bedrock, no annotation, no confirm2 evaluation, no Paper 2. The GRPO and decision-decoupling lines stay closed; their results are unchanged.

## Verdict: **CONDITIONAL GO**

The pilot is technically ready and well controlled. It is justified only as an **empirical screening pilot**, and five conditions are open:

| # | Condition | Why | What resolves it |
|---|---|---|---|
| 1 | **No methodological novelty** | E2 = Click / CPO, E3 = PRO / ListNet on in-context tool names; FIRST and LLM-as-Jev are the closest applications; E3 at τ = 1 is exactly name-weighted SFT ([N9-A](PT_N9A_literature_novelty_review.md), [N9-C](PT_N9C_training_methodology.md)) | Accept an empirical framing; do not rename Paper 1 |
| 2 | **Statistical power** | Primary MDE ≈ 3.9–5.1 pp (up to 5.6 with gold clustering): ~40–60% power for a true +3 pp ([N9-G](PT_N9G_preregistered_pilot_plan.md)). Supply is capped at 496 independent requests. | Accept it as a screening pilot for ≥ ~5 pp effects (threshold unchanged); a miss is inconclusive, not a null |
| 3 | **Label quality** | The functional-distinction rules are unvalidated heuristics. Ambiguity flags reach 70% of high-density diag items and are confounded with density by construction. | Registered sensitivities (unflagged; no `unclassified` ND); state the limitation in any write-up |
| 4 | **Budget** | Only Plan A (E1, E1w, E2) fits ≈ 1.2 GPU-h. Adding E3 needs ≈ 1.6 GPU-h. | Choose Plan A or Plan B |
| 5 | **Downtime** | W1 ≈ 80 min (Plan A) / 107 min (Plan B) of 7B downtime, above the 60-minute inference-window norm; W2 and W3 ≈ 30–43 min each | Explicit approval of W1's length, or split W1 |

**Prior evidence is pessimistic:**
- 2610.35981 and 2510.14824: such losses do not beat matched SFT.
- N3 / N7-B: hard-negative SFT and GRPO leave forced-choice discrimination unchanged.

A registered null is an acceptable outcome. In every case, the within-triple density analysis (all arms, plus E0) gives the first controlled test of the N7-E density association.

## What is ready

**Data** (built and audited, ok = true):
- **train:** 4,000 rows, with identical NO_CALL rows and exact-density capacity-aware tool rows;
- **dev:** 100 requests;
- **diag:** 396 requests in matched triples (sealed, with a guard), length-matched to a 0.38% median;
- **contamination:** zero overlap with all earlier requests and with confirm2.

**Code:**
- packed teacher-forced scoring (one forward instead of K);
- the trainer for E1, E1w, E2 and E3;
- scorer, power, selection / freeze and registered analysis;
- window plans, with in-window pack-check, preflight and time gates.

**Tests:** 13 N9 tests pass, and the main suite has 222 passed. Packed scores equal separate forwards under transformers 4.57.6, and the real trainer runs every arm on CPU.

**Preregistration:**
- the primary comparison;
- the fixed-sequence H2 (against name-weighted SFT);
- gates C3–C6, outcomes and sensitivities;
- frozen before training.

## Confirmation-set integrity

- **N2-confirm2** (610 requests; 305 tool / 305 NO_CALL; 3,050 items) is unevaluated, and its guard is unchanged.
- **Read only for exclusion and audit counts:** the builder excludes training and fresh requests that overlap it, and the audit counts overlaps. No label, candidate or prediction of it is used.
- **One pre-existing overlap was found:**
  - an N2 `train_hn` request on which S-HN was trained, with TF-IDF 0.842 to one confirm2 request;
  - it is not in N9 train;
  - it is registered for exclusion as a sensitivity (`results/PT_N9_confirm2_exclusions.json`).

## Not done (by instruction)

- No training or inference.
- No node contact.
- No Bedrock.
- No annotation.
- No confirm2 evaluation.
- No Paper 2.
- No change to frozen historical results.

Manuscripts v0.1 and v0.2 are unchanged, and Paper 1 is not renamed. **Waiting for explicit approval before any GPU window.**
