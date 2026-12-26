# Paper 1: research update v0.2 (2026-12-26). Not a submission draft

**Supersedes for planning only:** v0.1 (`archive/paper1_draft_v0.1_2026-12-25.md`, kept unchanged).

**Evidence:** every statement maps to a row of `reports/PT_manuscript_evidence_update.md`.

**Status:**
- **Not ready for submission:** no algorithmic contribution. N-series evidence is diagnostic until N2-confirm2 is evaluated.

## Working title (provisional)

*Small Specialised Tool Routers: Supervised Fine-Tuning Does the Work, Calibration Explains RL Gains, and Tool Discrimination Under Large Candidate Sets Remains Open*

## Revised abstract (draft)

**Model and comparisons:**
- **Router:** a 1.5B instruction model as a single-decision router: call one of K candidate tools, or abstain.
- **Compared:** supervised fine-tuning (SFT), GRPO and hard-negative variants, against a frontier model on identical items.

**Results:**
- **SFT** substantially improves routing and matches the frontier model on standard routing at a fraction of the cost [claims 1, 11].
- **GRPO** under the tested recipes does not outperform SFT [2].
- **A decomposition into call detection and tool discrimination** shows two things:
  - GRPO's gains over its SFT start are reproduced by recalibrating the call threshold [3], and raising the effective learning signal does not help [4];
  - hard-negative SFT markedly improves call detection without improving tool discrimination [5, 6].
- **Composing separate detectors and selectors** gives no measurable benefit over a calibrated single model [10].
- **Large candidate sets:** discrimination degrades with candidate-set size, chiefly with the density of near-duplicate distractors. The frontier model's remaining advantage is mainly discrimination [7, 8].
- **Recommendation:** routing post-training should be evaluated with calibration-only baselines, matched call rates and forced-choice discrimination [9].

## Changes vs v0.1

| v0.1 | v0.2 |
|---|---|
| SFT vs GRPO vs Kimi (D-079 to D-083) | kept (claims 1, 2, 11) |
| "GRPO does not help" | narrowed to "under the tested recipes"; mechanism added (call propensity, claim 3) |
| no methodological phase | N1–N7 added as evaluation methodology and negative results (claims 3–10) |
| hard-distractor gap to Kimi | localised to Decision 2 (discrimination) and distractor density (claims 7, 8) |

## Pending before a draft

1. **Review** of the evidence table by the authors.
2. **Confirmation:** an approved, single evaluation of the registered findings (claims 5, 6, 9) on N2-confirm2, with frozen metrics.
3. **Optionally:** the separately justified discrimination pilot (PT_N8_research_decision.md). It is not required for an evaluation paper.
