> **Status: historical draft (Historical Agent Execution Research, Phases 0–4H; archived by D-065, renamed in D-072).** Not part of the current papers.

# Paper outline — Agent Tool Calling Post-Training with SFT and GRPO

**Working title** (kept): *Agent Tool Calling Post-Training with SFT and GRPO*.
**Possible subtitle:** *Trade-offs between execution learning, invocation, termination, semantic arguments and capability preservation in a 1.5B model.*

The paper does **not** assume a positive GRPO contribution. Its question is empirical: what each post-training step (tool-calling SFT, execution-grounded GRPO, balanced execution SFT, corrective SFT, an inference-time controller, semantic-argument SFT) changes in a small model's agent behaviour, and at what cost.

Evidence for every claim is in [PROJECT_FINAL_EVIDENCE.md](PROJECT_FINAL_EVIDENCE.md); caveats are in [PAPER_LIMITATIONS.md](PAPER_LIMITATIONS.md).

## Abstract (draft skeleton; final numbers from PROJECT_FINAL_EVIDENCE.md)

1. **Problem:** small open models call tools when they should not, mis-fill arguments, fail to chain or retry, and fail to stop. Post-training is the usual fix, and its trade-offs are rarely measured on executable tasks under pre-registration.
2. **Setup:** Qwen2.5-1.5B-Instruct; a deterministic executable environment; BFCL v4 single- and multi-turn; GSM8K, IFEval and NQ-Open as capability checks; pre-registered gates; same-window paired comparisons with template-clustered CIs.
3. **Findings (phrase only those marked confirmatory in the evidence file):**
   - Tool-calling SFT mostly learns *when not to call*.
   - GRPO alone does not reach multi-step or retry skills at this budget; execution-verified SFT does, but induces over-calling.
   - Corrective SFT fixes termination loops but lowers execution success on familiar templates.
   - Rankings flip between evaluation distributions.
   - A deterministic guard removes repeat loops but does not raise success; a frozen same-size judge does not infer sufficiency.
   - P4-H semantic-argument SFT: (fill from P4H_final_comparison.md).
4. **Conclusion:** the dominant effect of each intervention is a shift along an invocation / termination trade-off. Evaluation independence and seeds change conclusions.

## 1. Introduction

- **Motivation:** agentic tool use requires several decisions in sequence: whether to call, which tool, which arguments, how to read the result, when to stop, and how to fail.
- **Question:** what does each common post-training stage buy a 1.5B model on executable tasks, and what does it cost elsewhere?
- **Contributions,** stated as empirical observations, not as novel methods. Each needs a literature check before submission:
  1. A pre-registered, phase-by-phase post-training study with executable evaluation and negative results kept.
  2. Evidence that the main axis of change is an invocation / termination trade-off rather than a uniform skill gain.
  3. Evidence that conclusions depend on evaluation-set independence: template overlap, the ranking flip, and the timezone erratum.
  4. A cleanly separated measurement of semantic argument accuracy versus schema validity (P4-H).
- **Explicitly not claimed:** a new RL algorithm, a new benchmark for external use, or cross-environment generalization.

## 2. Related work (positioning outline; citations to be verified, none invented)

| Theme | Works actually used or followed in this project | What to say |
|---|---|---|
| Function-calling benchmarks | BFCL v4 (Berkeley Function Calling Leaderboard), single- and multi-turn | Our external benchmark; we use its official scorer and splits |
| Tool-use SFT data | xLAM function-calling 60k (APIGen), When2Call, Glaive function calling v2 | Training sources of P2 and replay; we report decontamination |
| RL for LLM reasoning | GRPO (group-relative policy optimisation, as introduced for DeepSeekMath) | The algorithm of P4/P4-E, in a multi-turn, execution-grounded variant |
| Parameter-efficient fine-tuning | LoRA | All training runs |
| Capability checks | GSM8K, IFEval, Natural Questions (NQ-Open) | Regression suites |
| Base model | Qwen2.5 technical report | Model and chat template |
| Tool-use agents and abstention | (to survey: when-to-call / abstention, clarification, agent self-verification, LLM-as-judge for agents) | Position P4-F (calibration), P4-G (controllers) and P4-H (clarification) against this work |
| Evaluation contamination and independence | (to survey) | Position our template-level audit and the ranking flip |

**Rule:** every citation must be checked against the original source before inclusion. Rows marked "to survey" have no specific references yet, and none should be filled from memory.

## 3. Experimental setup

- **3.1 Model and compute:** Qwen2.5-1.5B-Instruct (pinned revision); LoRA r 16; one RTX 3090; bounded GPU windows (P0).
- **3.2 Data:** BFCL v4 frozen splits (P1); SFT pools with decontamination (P2); declared licenses (P0 audit).
- **3.3 Executable environment (P3):**
  - 15 synthetic tools, 31 families, deterministic worlds, failure injection;
  - hidden validators with oracle, alternative and negative gates;
  - later extensions: 4 P4-G tools, and 3 P4-H domains with 5 tools each.
- **3.4 Metrics:**
  - task success, invocation precision / recall;
  - unnecessary calls, multi-step completion, retry recovery;
  - correct / premature / forced termination;
  - semantic argument accuracy (P4-H), clarification accuracy;
  - BFCL accuracy, and the general suites.
- **3.5 Statistics and pre-registration:** paired deltas; template / scenario-clustered bootstrap; McNemar; gates in `DECISIONS.md` committed before runs; same-window comparisons.
- **3.6 Evaluation sets and their independence:** the audit table (P4-G, P4-H): which sets are confirmatory and which are regression-only.

## 4. Methods by phase (one paragraph and one table row each)

| § | Phase | Intervention | Start | Key design |
|---|---|---|---|---|
| 4.1 | P1 | none (baseline) | Base | BFCL holdout, scorer validation |
| 4.2 | P2 | tool-calling SFT | Base | xLAM + When2Call mixture chosen on dev |
| 4.3 | P3 | (environment only) | Base, E2 | executable baseline |
| 4.4 | P4 | execution-grounded GRPO, 4 arms | Base, E2, execution-SFT | R3 reward, 40 steps |
| 4.5 | P4-E | balanced execution SFT, then GRPO | E2 | verified demonstrations plus replay; R4 reward |
| 4.6 | P4-F | invocation / termination calibration SFT | s20w | T1/T2/T3 mixtures, 2 seeds |
| 4.7 | P4-G | inference-time controllers C0–C4 | s20w, T3s43 | deterministic guard, frozen judge, hybrid, oracle |
| 4.8 | P4-H | semantic-argument and clarification SFT | T3s43 (and s20w for H3) | contrastive matched examples, replay, 3 seeds |

## 5. Results (figure and table plan)

- **Table 1 (main):** the cross-phase evidence table from PROJECT_FINAL_EVIDENCE.md, grouped by evaluation distribution (BFCL ST holdout; P3 holdouts; P4-E/F confirm (template-overlapping); P4-G confirm; P4-H confirm). No cross-distribution comparison of absolute scores.
- **Figure 1:** the invocation / termination plane. Per checkpoint, unnecessary-call rate (no-tool tasks) against premature-termination rate, on one distribution at a time.
- **Figure 2:** distribution dependence. s20w vs T3s43 on P4-F confirm, P4-G confirm and P4-H confirm, with CIs.
- **Figure 3:** schema validity vs semantic correctness by checkpoint (P4-H-A analysis plus P4-H confirm).
- **Table 2:** capability drift (GSM8K, IFEval, NQ-Open, BFCL ST / MT) vs E2 and vs each start, with the D-045 materiality flags.
- **Table 3:** controller results (P4-G) and overhead.
- **Table 4:** P4-H seeds (per-seed deltas, mean, SD) and gates.

## 6. Analysis and discussion

- **6.1 What SFT learns first:** abstention (P2), then execution templates (P4-E). Each step moves calls in one direction.
- **6.2 Why GRPO alone did not help here:** there was zero reward signal on unreachable families, and dev gains did not replicate. Use the P4/P4-E learning-signal analysis; avoid general claims.
- **6.3 The invocation / termination trade-off:** P4-F and P4-G show it directly. The oracle ceiling (C4 about +10 pp) shows decisions are not the main bottleneck on new tasks; arguments and first actions are.
- **6.4 Semantic arguments and clarification (P4-H):** what changed, whether it is stable across seeds, and whether it preserved capability.
- **6.5 Evaluation methodology lessons:**
  - template overlap in "confirm" sets;
  - the ranking flip;
  - the timezone erratum, a misread failure mode found by trace analysis;
  - cross-window nondeterminism;
  - the value of pre-registration and of keeping negative results.

## 7. Limitations

Summarize [PAPER_LIMITATIONS.md](PAPER_LIMITATIONS.md): one model size, one synthetic environment, same author, few seeds, small clustered sets, and no human evaluation.

## 8. Conclusion

Draft the conclusion only from confirmatory findings.

## Appendices

- **A. Environment specification:** tools, families, gates, validator check types.
- **B. Pre-registered decisions:** D-045, D-058, D-061, D-063, D-064, verbatim.
- **C. Dataset manifests and decontamination.**
- **D. GPU windows and resource use.**
- **E. Full per-family results.**
- **F. Reproducibility checklist:** [REPRODUCIBILITY_CHECKLIST.md](REPRODUCIBILITY_CHECKLIST.md).
