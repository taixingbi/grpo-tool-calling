# Paper 1 — N8: method proposals (research proposals only; nothing implemented or trained)

**Decision:** D-090.

**Scope:** the four hypotheses requested for the next research direction.

**Outcome after N7-B (D-091):**
- **Hypothesis A** (decision decoupling) is **not recommended**: R3 failed, and the frozen two-model routers gave +0.4 pp.
- **Hypothesis B** (contrastive discrimination), evaluated as **D** (per-K persistence), targets the measured bottleneck (distractor density at large K). It is the only direction proposed further (PT_N8_research_decision.md), pending approval.
- **Hypothesis C** is a fallback if B's per-candidate scoring proves unstable.

**Common rules for any future cycle:**
- **Selection:** dev-only.
- **Confirmation:** one use of the fresh N2-confirm2 set (PT_N8_confirmation_dataset_audit.md), after a freeze.
- **Replication:** 3 training seeds.
- **Matching:** matched data and matched GPU time.
- **Mandatory baselines:**
  - S-conv and S-HN, each with a dev-fitted call threshold (calibration only);
  - the best frozen two-stage composite (N7-B);
  - existing GRPO.
- **Measurement:** Decision 2 is measured by **forced-choice accuracy** on tool items; Decision 1 by AUROC and matched call rates.

## Hypothesis A: decision decoupling

| Item | Content |
|---|---|
| Research question (falsifiable) | Does training separate call and selection objectives improve joint accuracy at matched call rate over a calibrated single model **and** over the frozen two-stage composite? |
| Closest prior work | MetaTool and When2Call (decomposed evaluation); Decision Token (arXiv:2412.01130); hidden-state necessity probes (arXiv:2605.09252, 2605.14038); SelectiveNet (joint selection head) |
| Potential novelty | Low to moderate: only as a controlled demonstration at K = 5–100 against calibration-only and frozen-composite baselines |
| Required controls | Calibration-only (D); frozen composite; data-matched SFT on the same items; compute-matched |
| Cost | About 0.5 GPU-h per seed and variant (LoRA, 250 steps); 3 seeds × 2 variants ≈ 3 GPU-h + one about 40-min evaluation window |
| Success criteria | Joint Δ ≥ +2 pp vs the best calibrated baseline, CI > 0, on confirm2 (close-variant MDE about 1.3–2 pp; PT_N8 power); NO_CALL at matched rate, lower bound > −1 pp |
| Why it might fail | If the frozen composite already captures the complementary information (N7-B R3), a trained version has nothing to add; a shared backbone may re-entangle the decisions |

## Hypothesis B: contrastive tool discrimination

| Item | Content |
|---|---|
| Research question | Does a contrastive objective over confusable candidates (gold vs semantic / lexical hard negatives in the **same** prompt, positive gold target) improve forced-choice accuracy of a 1.5B generative selector at K = 50–100 beyond SFT with the same hard negatives? |
| Closest prior work | ToolRet-train, COLT, ProTIP (retrievers); MagicSelector (reranker, preprint); Tools Inside-Out (hard negatives with a **no-call** target, the opposite label) |
| Potential novelty | Moderate: a generative in-context selector, with the call decision held fixed and per-K evaluation |
| Required controls | SFT on identical items and candidate sets (the same negatives, cross-entropy only); random-negative contrastive control; calibration-only call threshold applied identically; compute-matched |
| Cost | About 0.5–0.7 GPU-h per seed (sequence log-probs of K names are needed per example: cap at 16 sampled negatives); 3 seeds × 2 arms ≈ 4 GPU-h |
| Success criteria | Forced-choice Δ ≥ +2 pp vs matched SFT, pooled K = 50 + 100, CI > 0; no loss at K = 5 (lower bound > −1 pp); unseen-tool Δ ≥ 0 |
| Why it might fail | S-HN vs S-ctrl already showed that hard negatives in SFT give only +2 pp discrimination; the bottleneck may be capacity or context, not the objective; scoring multi-token names adds length bias |

## Hypothesis C: listwise tool ranking

| Item | Content |
|---|---|
| Research question | Does optimising the ranking of all K candidates (listwise loss over per-candidate name log-probs, or LiPO-style preference lists) improve top-1 forced-choice accuracy and calibration at large K over single-answer SFT? |
| Closest prior work | RankGPT, RankZephyr, LiPO (documents / alignment); ToolRerank and MagicSelector (tool rerankers) |
| Potential novelty | Moderate: a listwise objective inside a generative router, compared at matched call rate |
| Required controls | Single-answer SFT on the same data; pairwise (DPO-style) control; calibration-only; compute-matched (listwise training costs more forward passes) |
| Cost | About 1 GPU-h per seed (K-way scoring); 3 seeds ≈ 3 GPU-h + evaluation |
| Success criteria | Top-1 forced-choice Δ ≥ +2 pp at K = 50 + 100, CI > 0; MRR reported; not worse at K = 5 |
| Why it might fail | Ranking quality may improve without top-1 gains; per-candidate scoring on a 3090 limits list sizes; length normalisation choices can dominate |

## Hypothesis D: candidate-set-aware learning

| Item | Content |
|---|---|
| Research question | Does the benefit of any discrimination objective (B or C) persist, shrink or grow as K increases from 5 to 100, and does training with a K curriculum or K-matched mixing change that slope? |
| Closest prior work | LongFuncEval, RAG-MCP (degradation with K, large models); N2 K-mixed training (this project) |
| Potential novelty | Moderate as a scaling study for small models with separated decisions |
| Required controls | The same method trained at a fixed K (20) vs mixed K; a position-randomisation control; a description-length control |
| Cost | It reuses B / C runs plus one fixed-K variant (+1.5 GPU-h) |
| Success criteria | A K × method interaction estimated with request-clustered CIs; the claim is "the effect persists at K = 100" only if Δ at K = 100 has CI > 0 |
| Why it might fail | Interaction tests need more requests than main effects (confirm2: 305 tool requests); it may stay descriptive |

## Ordering and stop conditions (any approved cycle)

1. **Prerequisite:** the N7-B outcome (see the decision).
2. **Pilot:** one arm + its matched control, 1 seed, dev only.
   - **Stop if:** dev forced-choice Δ < +1 pp.
3. **Replication:** 3 seeds on dev.
   - **Stop if:** the seed-mean Δ CI includes 0.
4. **Confirmation:** a single confirm2 evaluation with frozen criteria.
5. **Not reopened:** no difficulty-aware GRPO, no reward changes, and no further SFT variants without registration.
