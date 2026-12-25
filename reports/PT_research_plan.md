# Paper 1 — Tool Routing Post-Training with SFT and GRPO: research plan

**Decisions:** D-072 (naming), D-073 (data, protocol and pre-registration).

## Question

Can specialized post-training improve the routing accuracy, NO_CALL decisions and generalization of a small LLM (Qwen2.5-1.5B-Instruct)?

## Task

Strictly single-decision routing. Input: user request + candidate tools (Tool IDs, names, descriptions). Output: exactly `NO_CALL` or one candidate Tool ID.

**Out of scope:** argument generation, execution, multi-step agents, orchestration and answers.

## Design

| Arm | Description |
|---|---|
| A | frozen base |
| B | LoRA SFT on correct decisions |
| C | GRPO from base with a verifiable 0 / 1 decision reward |
| D | GRPO from the dev-selected SFT checkpoint |

- **Same everything:** the same data, candidates, prompt, parser and decoding for every arm.
- **References:** the frozen 7B, and the frozen base's inference-time calibration (from the Baseline).

**Data:** an independent partition (PT-A, [PT_dataset_audit.md](PT_dataset_audit.md)) with seen-tool, unseen-tool, unseen-family, NO_CALL and lexically hard test tracks.

**Protocol:** [PT_evaluation_protocol.md](PT_evaluation_protocol.md) (S1–S4, dev-only selection, sealed test).

## Why this design

The Baseline found three weaknesses in the frozen 1.5B:
- it over-calls (NO_CALL accuracy about 35–45%);
- it is sensitive to the identifier format (opaque IDs vs names);
- it is strongly lexical in practice.

Post-training targets the first directly. The fixed-representation design ensures gains are not just a prompt change. The hard and unseen tracks test whether learning transfers beyond lexical matching and beyond training tools.

## Plan (this session)

1. **Data and protocol** (done before any training).
2. **One GPU window:**
   - base dev / test evaluation;
   - the representation chosen on dev;
   - SFT with 4 checkpoints, selected on dev;
   - GRPO pilots C and D, 150 steps each, 3 checkpoints, selected on dev;
   - sealed test inference.
3. **After the window:** freeze, then a single test analysis and reports.

## Next steps (after this session)

- **Longer GRPO** if the pilots show signal.
- **Seeds:** at least 3 for the selected recipes.
- **Position robustness** for the trained arms.
- **Human audit** of the hard and NO_CALL labels.
- **A second model family.**

## Replication session (D-078 / D-079)

**Protocol:** [PT_R1_replication_protocol.md](PT_R1_replication_protocol.md).

**Results:**
- [PT_R2](PT_R2_multiseed_results.md): seeds;
- [PT_R3](PT_R3_compute_matched_comparison.md): compute matching;
- [PT_R4](PT_R4_grpo_learning_curve.md): GRPO curve, extension not run;
- [PT_R5](PT_R5_second_model_family.md): Granite, not run;
- [PT_R6](PT_R6_reward_signal_analysis.md): reward signal;
- [PT_R7](PT_R7_generalization.md): generalisation.

**Summary:** [PT_replication_summary.md](PT_replication_summary.md). **Limitations:** [PT_limitations.md](PT_limitations.md).

**Paused:** further Paper 1 training waits for the frontier-model Baseline comparison (D-079).
