# Paper 1 — N8: formal research decision after N7-B

**Decision:** D-091.

**Gates:** the registered N7-B criteria R1–R4 (PT_N7B_matched_call_rate_protocol.md §6), applied without modification.

**Evidence status:** all evidence is diagnostic (the N2 eval was previously inspected). The fresh confirmation set N2-confirm2 was built but **not** evaluated.

## Registered criteria

| Criterion | Result | Status |
|---|---|---|
| **R1** upward calibration explains S-HN | S-HN at S-conv's call rate: correct-tool −0.1 pp [−1.5, +1.5]; NO_CALL 14.9 vs 13.2 | **holds** |
| **R2** discrimination differs | forced choice S-HN − S-conv −0.7 [−2.1, +0.9]; G-uni − start +0.3 [−0.1, +0.7] | **no difference** |
| **R3** decoupling headroom (≥ +2 pp, CI > 0) | best detector + best chooser vs best calibrated single: **+0.4 [−0.1, +1.0]** (with threshold uncertainty [−0.5, +1.3]) | **fails** |
| **R4** per K (descriptive) | forced choice 90 → 73–76% (trained), call AUROC 0.95 → 0.77 (S-HN), K = 5 → 100 | both decisions degrade |

## Outcome: **1, NO-GO for the decision-decoupling method line**

**Why the outcome applies:** calibration plus improved call detection explain the observed gains, and the combined router fails the registered criterion. Specifically:
1. **GRPO:** its gains are reproduced by a call threshold (N7-A, exact, downward).
2. **Hard-negative SFT:** its gain is better call ranking (AUROC 0.87 vs 0.66). Raised to S-conv's call rate it equals S-conv (R1).
3. **Tool discrimination:** identical for S-conv, S-HN and GRPO (R2). Composing frozen detectors and choosers adds +0.4 pp at about twice the inference (R3).

**Actions (per the outcome):**
- **Close:** the decision-decoupling method line is closed. Method A / B / C proposals (PT_N7D) are archived as superseded.
- **Preserve:** the negative findings are kept (reports N7–N8; frozen artifacts unchanged).
- **Consolidate the evaluation contribution:**
  - matched-call-rate evaluation;
  - forced-choice discrimination;
  - exact downward calibration controls;
  - the transition decomposition (PT_manuscript_evidence_update.md).
- **Recommend:** manuscript completion. A separately justified next direction is described below. It is not authorised.

## Separately justified direction (proposal only; needs approval)

**Rationale:** the measured bottleneck is **Decision 2 under distractor density at large K**.
- **Forced choice:** it loses 14–17 pp from K = 5 to 100, concentrated in items with many near-duplicate distractors.
- **The frontier gap:** Kimi's lead on identical items is mostly discrimination.

**The most defensible hypothesis** is B (contrastive discrimination with a positive gold target and the call decision held fixed), evaluated as D (per-K persistence).
- **Novelty:** moderate. The closest prior work is MagicSelector (reranker) and ToolRet-train / COLT (retrievers). The open element is a small *generative in-context* selector at controlled K with calibration-controlled evaluation (PT_N8_research_gap_review.md).

**Minimal controlled pilot (if approved; nothing prepared to run):**

| Item | Content |
|---|---|
| Arms | (i) SFT on the N2 tool items with the same hard-negative candidate sets (cross-entropy); (ii) the same items with an added contrastive / listwise term over in-prompt candidates; both from S-conv; 1 seed pilot, then 3 seeds |
| Baselines | S-conv and S-HN, each with a dev-calibrated call threshold; forced-choice accuracy as the primary metric |
| Primary metric | forced-choice accuracy at K = 50 + 100 (Decision 2), request-clustered |
| Success | Δ ≥ +2 pp vs arm (i), CI > 0, on N2-confirm2 (close-variant MDE about 1.3–2 pp with 305 tool requests); no loss at K = 5 (lower bound > −1 pp) |
| Stop conditions | dev Δ < +1 pp after the pilot; seed-mean CI includes 0; any contamination finding |
| GPU | about 0.6 GPU-h per arm-seed training (K-way scoring capped at 16 negatives) → pilot about 1.2 GPU-h; 3 seeds about 3.6 GPU-h; plus two inference windows of about 30–40 min each (dev, then one confirm2 evaluation) |
| Power | 305 tool requests in confirm2; enough for close variants (MDE about 1.6 pp on tool items for related models), not for distant recipes |

**Not started:** no training, GPU windows, Bedrock calls, annotation, confirm2 evaluation or Paper 2.
