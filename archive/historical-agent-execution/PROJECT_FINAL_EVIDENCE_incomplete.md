> **Status: INCOMPLETE DRAFT, superseded (archived under D-072).** This draft was started before the roadmap reset (D-065)
> and was never finished: the Phase 4-H results placeholder below was never filled. The authoritative Phase 4-H record is
> [P4H_final_comparison.md](../../reports/P4H_final_comparison.md). Kept only for provenance; do not cite it.

# Project final evidence — Phases 0 to 4-H

This is the cross-phase evidence base for the paper *Agent Tool Calling Post-Training with SFT and GRPO*. Every number comes from a phase report or a `results/*.json` file; the source is given per row.

**Absolute scores are grouped by evaluation distribution and must not be compared across groups.** Each group is a different test set with different difficulty and a different overlap with training.

<!-- P4H-RESULTS -->

## 1. Checkpoints

| Checkpoint | Start | Training data | Method | Phase / decision |
|---|---|---|---|---|
| Base | — | — | Qwen2.5-1.5B-Instruct @ 989aa79 | P1 |
| E2 | Base | 5,000 rows: xLAM 4,750 + When2Call 250 (decontaminated) | LoRA SFT, 312 steps | P2, chosen on dev |
| d020 (arm D) | E2 | environment train tasks (on-policy) | multi-turn GRPO, reward R3, step 20 of 40 | P4, chosen on dev |
| s20w | E2 | 950 rows: execution-verified environment demonstrations (20% direct / unsupported) + replay 30% When2Call / 70% xLAM | LoRA SFT | P4-E, chosen on dev |
| gs030 | s20w | environment train tasks | GRPO, reward R4, step 30 | P4-E |
| T3s43 | s20w | T3: 786 verified invocation / termination demonstrations (env + plain formats) + 300 s20w replay | LoRA SFT, 60 steps, seed 43 | P4-F, "best failing" on dev |
| H1 | T3s43 | 695 P4-H contrastive demonstrations (training domain only) | LoRA SFT, 60 steps, seed 42 | P4-H ablation |
| H2 (seeds 42 / 43 / 44) | T3s43 | H1 + 360 replay rows of the T3 mixture | LoRA SFT, 60 steps | P4-H primary, no seed selection |
| H3 | s20w | as H2 | LoRA SFT, 60 steps, seed 42 | P4-H secondary (D-064) |

## 2. Evaluation distributions

| Group | Set | n | Independence | Use |
|---|---|---:|---|---|
| A | BFCL v4 single-turn holdout | 3,175 | frozen in P1; reused in every phase | P2 confirmatory; later phases regression |
| B | P3 pooled holdouts (id / unseen family / unseen tool) | 402 | P3 templates, held out from training templates | P3, P4 confirmatory |
| C | P4-E confirm | 402 | fresh instances; **templates overlap the P3 holdouts** (~85% shared) | P4-E confirmatory (regression-style) |
| D | P4-F confirm (env and plain formats) | 402 | 148 exact and 343 of 402 templates shared with the P3 holdouts | P4-F confirmatory (regression-style); later regression |
| E | P4-G confirm | 288 | 0 exact / template / near-duplicate overlap; 4 new tools | P4-G confirmatory; P4-H regression |
| F | **P4-H confirm (support domain)** | 256 | 0 text overlap with anything; no tool, argument or enum shared with training; same family logic | P4-H confirmatory |
| G | BFCL v4 multi-turn (odd scenarios) | 400 | used in P4-F, P4-G, P4-H | regression |
| H | GSM8K / IFEval / NQ-Open, fixed P3 subset | 200 / 150 / 200 | reused P3–P4-G | regression |
| H′ | **fresh** GSM8K / IFEval / NQ-Open / GSM8K-with-tools (P4-H) | 200 / 150 / 200 / 200 | never used before P4-H | P4-H capability check |
