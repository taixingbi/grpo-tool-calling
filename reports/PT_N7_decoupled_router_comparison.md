# Paper 1 — N7: decoupled (two-model) routers vs single models, without training

**Decision:** D-090.

**Status:** registered criterion R3 (PT_N7B §6), applied unchanged.

**Selection:** all combinations and thresholds were selected on **N2 dev** and frozen (`results/PT_N7B_freeze.json`) before any eval analysis.

**Router:** R(detector, chooser, τ): call iff the detector's first-token score ≥ τ; the tool is the chooser's forced choice.

## 1. Dev selection (frozen)

| Quantity (N2 dev, 960 items / 720 tool) | Result |
|---|---|
| Best detector by AUROC | S-HN 0.853 (S-HN start 0.849, G-dyn 0.850, S-conv 0.686) |
| Best chooser by forced-choice accuracy | G-anchor 0.829 (start 0.828, G-dyn 0.828, S-HN 0.824, S-conv 0.810) |
| Best single model at its dev-optimal τ | G-anchor 0.740 |
| Best of all 81 detector × chooser pairs | **G-anchor + G-anchor (a single model)**; the best true pair is 0.739 |
| R3 registered pair | S-HN detector + G-anchor chooser (τ = −0.69) |
| User-specified primary pair | S-HN detector + S-conv chooser (τ = −0.69) |

**Dev result:** on dev, no combination beat the best single model.

## 2. Eval results (3,000 items)

| Router | Joint | Correct-tool | NO_CALL | Call rate | Δ vs best single (G-anchor calibrated) [95% CI] | CI with threshold uncertainty |
|---|---:|---:|---:|---:|---|---|
| **R3 pair:** S-HN det. + G-anchor cho. | **73.4** | 77.4 | 61.6 | 78.6 | **+0.4 [−0.1, +1.0]** | [−0.5, +1.3] |
| **User primary:** S-HN det. + S-conv cho. | 73.4 | 77.3 | 61.6 | 78.6 | +0.4 [−0.8, +1.5] | [−1.1, +1.7] |
| Dev-selected (= G-anchor calibrated) | 73.0 | 75.8 | 64.8 | 75.9 | 0 | — |
| S-HN calibrated | 73.2 | 77.1 | 61.6 | 78.6 | — | — |
| S-HN greedy | 71.9 | 71.2 | 73.9 | 67.6 | — | — |
| S-conv calibrated | 64.9 | 76.9 | 28.8 | 84.7 | — | — |
| S-conv greedy | 64.5 | 81.6 | 13.2 | 94.9 | — | — |

**Other paired differences (pp):**

| Comparison | Δ [95% CI] |
|---|---|
| R3 pair − S-HN calibrated | +0.2 [0.0, +0.5] |
| R3 pair − S-conv greedy | +9.0 [+6.3, +11.7] |
| User pair − S-HN calibrated | +0.2 [−0.9, +1.2] |

**Registered R3:**
- **Criterion:** Δ ≥ +2 pp with CI > 0.
- **Result: FAILS** (+0.4 pp).

**Figure:** `reports/figures/pt_n7b_combined_router.svg`.

## 3. Why decoupling adds nothing here

- **Choosers are interchangeable.** Forced-choice accuracy of S-conv, S-HN and the GRPO arms differs by ≤ 0.7 pp (N7 matched-call-rate analysis §1). Swapping the chooser cannot help.
- **The best detector already comes with an equally good chooser.** The hard-negative family's single models combine the best Decision-1 ranking with Decision-2 accuracy equal to S-conv's. A calibrated threshold on that single model captures almost everything (73.2 vs 73.4).
- **Hard-negative training is the complementary capability, not decoupling.** The capabilities are not complementary *across* existing models in a way that composition can exploit.

## 4. Diagnostic bounds (NOT deployable; they use eval labels)

| Bound | Joint |
|---|---:|
| Perfect call decision + S-conv forced choice | 86.8 |
| Perfect call decision + S-HN forced choice | 86.3 |
| Best single model with an eval-optimal τ (S-HN / G-anchor) | 73.2 / 73.4 |

**Reading the bounds:**
- **The gap to the perfect-call bound (about 13 pp) is Decision 1 headroom.** Better call detection could still matter a lot.
- **The forced-choice ceiling** (about 82% of tool items, 74–76% at K = 100) is the Decision-2 headroom.
- **Dev-fitted thresholds are near eval-optimal** (73.0–73.2 vs 73.2–73.4).

## 5. Inference cost

- **Requests per item:** a two-model router needs two passes over the same prompt: the detector's first token and the chooser's constrained decode.
  - **Measured median latency:** about 2.0 s per request for both request types at 48-way concurrency on one RTX 3090.
  - **Compute:** prompts are 0.2–2.5k tokens, so compute roughly doubles. With one GPU and LoRA serving, both models can share one base model (multi-LoRA), so memory does not double.
- **Benefit:** +0.2 pp over calibrated S-HN alone, which does **not** justify the cost.
- **Conclusion:** accuracy alone would be insufficient for deployment superiority even if the criterion had passed.

## 6. Conclusion

- **Registered criterion:** R3 fails.
- **What the gains are:** a calibrated threshold plus the better call ranking from hard-negative SFT explain the observed gains.
- **Combining frozen models:** gives no measurable advantage.
- **Decision:** this is **Outcome 1 (NO-GO)** for the decision-decoupling method line (PT_N8_research_decision.md).
