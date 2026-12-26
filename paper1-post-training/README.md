# Paper 1 — Tool Routing Post-Training with SFT and GRPO (active)

**Formerly "Paper 2"** (D-072).

**Question:** can specialized post-training improve a small LLM's routing accuracy, NO_CALL decisions and generalization?

**Model:** Qwen2.5-1.5B-Instruct @ 989aa79, with frozen Qwen2.5-7B-Instruct as a reference.

**Task:** strictly single-decision routing. Request + candidate tools (names, descriptions, Tool IDs) → exactly `NO_CALL` or one candidate Tool ID. No arguments, execution, multi-step agents or answers.

| Arm | Start | Training |
|---|---|---|
| A | base | none |
| B | base | LoRA SFT |
| C | base | GRPO |
| D | selected SFT checkpoint | GRPO |

## Layout

| Path | Contents |
|---|---|
| `data/` | dataset build (`pt_build.py`) and audit (`pt_audit.py`) → `data/processed/pt/` (gitignored), freeze record `data/manifests/derived/pt_bench.json` |
| `train/` | SFT data preparation (`pt_make_sft.py`) and the single-turn routing GRPO trainer (`grpo_routing.py`); SFT itself uses `src/training/sft_train.py` |
| `eval/` | vLLM evaluation with sealed test outputs (`pt_eval.py`), checkpoint selection (`pt_select.py`), analysis (`pt_analyze.py`) |
| `configs/` | frozen SFT / GRPO configurations |

**Reports:**
- [PT_research_plan.md](../reports/PT_research_plan.md)
- [PT_dataset_audit.md](../reports/PT_dataset_audit.md)
- [PT_evaluation_protocol.md](../reports/PT_evaluation_protocol.md)
- [PT_sft_results.md](../reports/PT_sft_results.md)
- [PT_grpo_results.md](../reports/PT_grpo_results.md)
- [PT_comparison.md](../reports/PT_comparison.md)
- [PT_progress_report.md](../reports/PT_progress_report.md)

## Methodological phase (experiment index, D-084 to D-089)

| Step | Decision | Report(s) | Status |
|---|---|---|---|
| N1 literature, failure mechanisms, registered gates | D-084 | [PT_N1_literature_review](../reports/PT_N1_literature_review.md), [PT_N1_failure_mechanisms](../reports/PT_N1_failure_mechanisms.md), [PT_N1_method_proposal](../reports/PT_N1_method_proposal.md) | done |
| N2 hard-negative data, splits, audit | D-085 | [PT_N2_dataset_construction](../reports/PT_N2_dataset_construction.md), [PT_N2_contamination_audit](../reports/PT_N2_contamination_audit.md) | done (audit passes) |
| N3 SFT pilots (hard-negative, control, curriculum) | D-086 | [PT_N3_sft_pilot_results](../reports/PT_N3_sft_pilot_results.md) | done |
| N4 GRPO pilots (uniform, dynamic sampling, anchoring) | D-087 / D-088 | [PT_N4_grpo_pilot_results](../reports/PT_N4_grpo_pilot_results.md), [PT_N4_learning_signal_analysis](../reports/PT_N4_learning_signal_analysis.md) | done; **NO-GO** |
| N5 / N6 comparison, decision, follow-up | D-086 / D-088 | [PT_N5_controlled_comparison](../reports/PT_N5_controlled_comparison.md), [PT_N5_research_decision](../reports/PT_N5_research_decision.md), [PT_N6_followup_plan](../reports/PT_N6_followup_plan.md) | done |
| N7 decision-decoupling diagnostics (CPU) | D-089 | [PT_N7A](../reports/PT_N7A_decision_diagnostics.md), [PT_N7B protocol](../reports/PT_N7B_matched_call_rate_protocol.md), [PT_N7C](../reports/PT_N7C_literature_novelty_review.md), [PT_N7D](../reports/PT_N7D_decoupled_learning_proposal.md) (superseded), [PT_N7 decision](../reports/PT_N7_research_decision.md) (superseded) | done |
| N7-B inference window, matched call rates, combined routers, large-K analysis | D-090 / D-091 | [inference](../reports/PT_N7B_inference_results.md), [matched call rate](../reports/PT_N7_matched_call_rate_analysis.md), [combined routers](../reports/PT_N7_decoupled_router_comparison.md), [large K](../reports/PT_N7_large_candidate_failure_analysis.md) | done; **NO-GO** for decoupling |
| N8 confirmation set, gap review, proposals, decision, manuscript evidence | D-090 / D-091 | [confirm2 audit](../reports/PT_N8_confirmation_dataset_audit.md), [gap review](../reports/PT_N8_research_gap_review.md), [proposals](../reports/PT_N8_method_proposal.md), [decision](../reports/PT_N8_research_decision.md), [evidence](../reports/PT_manuscript_evidence_update.md) | confirm2 sealed, unevaluated; discrimination pilot awaiting approval |
| N9 semantic tool discrimination: literature, controlled-density data, E1 / E1w / E2 / E3 methodology, controls, feasibility, evaluation, preregistered pilot, decision | D-092 | [N9-A](../reports/PT_N9A_literature_novelty_review.md), [N9-B](../reports/PT_N9B_distractor_density_dataset.md), [N9-C](../reports/PT_N9C_training_methodology.md), [N9-D](../reports/PT_N9D_experimental_controls.md), [N9-E](../reports/PT_N9E_technical_feasibility.md), [N9-F](../reports/PT_N9F_evaluation_protocol.md), [N9-G](../reports/PT_N9G_preregistered_pilot_plan.md), [decision](../reports/PT_N9_research_decision.md) | prepared (CPU); **paused** (D-093) |
| Unified Tool Routing Benchmark: policy, inventory, UTRB-v1, contamination, registry, coverage, comparison, inference plan, N9 reassessment | D-093 | [benchmark dir](benchmark/README.md), [inventory](../reports/PT_unified_dataset_inventory.md), [design](../reports/PT_unified_benchmark_design.md), [contamination](../reports/PT_unified_contamination_audit.md), [registry](../reports/PT_unified_model_registry.md), [coverage](../reports/PT_unified_prediction_coverage.md), [comparison](../reports/PT_unified_comparison.md), [inference plan](../reports/PT_unified_inference_plan.md), [N9 reassessment](../reports/PT_N9_reassessment.md) | done (CPU) |
| UTRB-v1 completion: missing inference (window, 7B, Kimi, CPU baselines), unified joint + forced tables, frontier, efficiency, failure analysis, N9 reassessment, confirm2 plan | D-094 | [comparison](../reports/PT_unified_comparison.md), [inference](../reports/PT_unified_inference_results.md), [frontier](../reports/PT_unified_frontier_comparison.md), [efficiency](../reports/PT_unified_efficiency_analysis.md), [failures](../reports/PT_unified_failure_analysis.md), [confirm2 plan](../reports/PT_final_confirmation_plan.md), [evidence v0.3](manuscript/paper1_evidence_update_v0.3_2026-12-26.md) | done |
| Final confirmation on confirm2 (frozen methods, one evaluation) | D-095 | [results](../reports/PT_final_confirmation_results.md), [plan](../reports/PT_final_confirmation_plan.md), [evidence v0.4](manuscript/paper1_evidence_update_v0.4_2026-12-26.md) | done |

## Skill-first preparation (experiment index, D-096)

| Step | Decision | Report(s) | Status |
|---|---|---|---|
| S0 literature, skill definition, gaps, designs, dataset audit, Paper 2 foundations | D-096 | [S0_research_decision](../reports/S0_research_decision.md) (index of all eleven S0 reports) | done (CPU only) |
| S0 pool audit (unused-request inventory for a future confirm3) | D-096 | [S0_dataset_and_contamination_plan](../reports/S0_dataset_and_contamination_plan.md); `skills/s0_pool_audit.py`; `results/S0_pool_audit.json` | done |
| S1 minimum skill pilot (P0 confirm3 build + W1–W3 + Kimi) | — | [S0_controlled_experiment_design §7](../reports/S0_controlled_experiment_design.md) | **awaiting approval** |
