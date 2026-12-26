# Repository index

| Research unit | Status | Index | Code | Reports | Results | Decisions |
|---|---|---|---|---|---|---|
| **Paper 1 (working, D-096) — Skill optimization vs model post-training** | **S0 prepared; pilot awaiting approval** | [reports/S0_research_decision.md](reports/S0_research_decision.md) | `paper1-post-training/skills/` (S0: `s0_pool_audit.py`) | `reports/S0_*.md` | `results/S0_pool_audit.json` | D-096 |
| **Paper 2 (working, D-096) — Continual skill learning** | literature only | [reports/S0_paper2_continual_skill_learning.md](reports/S0_paper2_continual_skill_learning.md) | — | `reports/S0_paper2_continual_skill_learning.md` | — | D-096 |
| Paper 1 post-training study (SFT, GRPO; the post-training half of the skill comparison) | complete (D-095) | [paper1-post-training/README.md](paper1-post-training/README.md) | `paper1-post-training/` (imports `paper1-tool-routing/routing/` read-only; reuses `src/training/sft_train.py`, `src/training/grpo/loss.py`) | `reports/PT_*.md` | `results/PT_*.json`; per-run outputs in `results/pt_runs/` (gitignored) | D-072 onward |
| Baseline — Tool Routing Baseline | complete | [baseline/README.md](baseline/README.md) | `paper1-tool-routing/` | `reports/P1*_*.md`, `reports/PAPER1_*.md`, [BASELINE_final_summary.md](reports/BASELINE_final_summary.md) | `results/P1_*.json`, `results/P1E_*.json` | D-065, D-066, D-068 to D-071 |
| Paper 2 — Online Continual Learning | planned | [paper2-online-continual-learning/README.md](paper2-online-continual-learning/README.md) | — | [PAPER2_roadmap.md](reports/PAPER2_roadmap.md) | — | — |
| Historical Agent Execution Research (Phases 0–4H) | archived | [archive/historical-agent-execution/README.md](archive/historical-agent-execution/README.md) | `src/`, `scripts/p1_*`–`p4h_*`, `configs/` | `reports/P0_*` … `P4H_*` | `results/` (phase files) | D-001 to D-064, D-067 |

**Shared infrastructure:**

| Path | Contents |
|---|---|
| `scripts/gpu/` | window drivers, serving, embedding |
| `scripts/p4g_window_local.sh` | workstation side of a GPU window |
| `scripts/check_artifacts.py` | publication guard |
| `src/inference/` | vLLM client |
| `tests/` | all units |

**Data:**
- `data/raw/` (sources, gitignored)
- `data/processed/` (derived, gitignored)
- `data/manifests/` (committed hashes and counts)

**Naming history:** [reports/MIGRATION_MAP.md](reports/MIGRATION_MAP.md).

## External repository

`bedrock-runtime` (private; canonical name; `benchmark-bedrock` appears to be its former name): the Bedrock Converse runtime and benchmarks. `benchmarks/tool_routing/` runs a frozen Bedrock model on the Baseline P1-B benchmark, importing the prompt, scorer and frozen data from this repository (D-080).

## Paper 1 evaluation round PT-F (D-081)

| Item | Path |
|---|---|
| Reports | `reports/PT_F1_frontier_paired_comparison.md` (protocol + blocker), `PT_F2_candidate_scalability.md`, `PT_F3_automated_failure_analysis.md`, `PT_F4_accuracy_latency_cost.md`, `PT_final_evidence_summary.md`, `PT_manuscript_outline.md` |
| Results | `results/PT_F_comparison.json` (aggregates), `results/PT_F2_scale_audit.json` |
| Code | `paper1-post-training/data/pt_f2_scale_audit.py`, `pt_f_items.py`; `paper1-post-training/eval/pt_f_analyze.py` |
| Figures | `reports/figures/pt_f_scalability.svg`, `pt_f_accuracy_cost.svg` |
| Deferred audit | `paper1-post-training/annotation/pt_f_flags.json` (ids only) |
| Manuscript | `paper1-post-training/manuscript/archive/paper1_draft_v0.1_2026-12-25.md` (archived v0.1), `paper1-post-training/manuscript/paper1_research_update_v0.2_2026-12-26.md` (research update, not a draft) |

## Paper 1 methodological phase N1–N8 (D-084 to D-091)

| Item | Path |
|---|---|
| Reports | `reports/PT_N1_literature_review.md`, `PT_N1_failure_mechanisms.md`, `PT_N1_method_proposal.md`, `PT_N2_dataset_construction.md`, `PT_N2_contamination_audit.md`, `PT_N3_sft_pilot_results.md`, `PT_N4_grpo_pilot_results.md`, `PT_N4_learning_signal_analysis.md`, `PT_N5_controlled_comparison.md`, `PT_N5_research_decision.md`, `PT_N6_followup_plan.md`, `PT_N7A_decision_diagnostics.md`, `PT_N7B_matched_call_rate_protocol.md`, `PT_N7C_literature_novelty_review.md`, `PT_N7D_decoupled_learning_proposal.md` (superseded), `PT_N7_research_decision.md` (superseded), `PT_N7B_inference_results.md`, `PT_N7_matched_call_rate_analysis.md`, `PT_N7_decoupled_router_comparison.md`, `PT_N7_large_candidate_failure_analysis.md`, `PT_N8_confirmation_dataset_audit.md`, `PT_N8_research_gap_review.md`, `PT_N8_method_proposal.md`, `PT_N8_research_decision.md`, `PT_manuscript_evidence_update.md` |
| Code | `paper1-post-training/data/pt_n2_build.py`, `pt_n2_audit.py`; `train/pt_n2_make_inputs.py`; `eval/pt_n1_failure.py`, `pt_n_analyze.py`, `pt_n_figures.py`, `pt_n4g_analyze.py` (GRPO pilot, D-087), `pt_n4g_posthoc.py` (post-hoc threshold check, D-088); `train/grpo_routing.py` (`--gen-chunk`, `--preflight`, group-type logging); `scripts/gpu/pt_n4g_preflight.sh`; plans `scripts/gpu/plans/pt_n4.plan`, `pt_n4g.plan` (+ `_jobs.txt`); tests `tests/test_pt_n4g.py`; N7: `eval/pt_n7a_diagnostics.py`, `eval/pt_n7_figures.py`, `pt_eval.py --forced-only/--only-label/--nocall-seq` (prepared), plans `scripts/gpu/plans/pt_n7b.plan` (+ `_jobs.txt`, not launched), tests `tests/test_pt_n7.py`; N7-B / N8: `eval/pt_n7b_logprob_check.py`, `eval/pt_n7b_analyze.py` (`--select` freeze), `eval/pt_n7e_large_k.py`, `eval/pt_n7b_figures.py`, `data/pt_n8_build.py`, `data/pt_n8_audit.py`, `data/pt_n8_power.py`; `pt_eval.py` refuses `data/processed/pt/n8` without `PT_N8_CONFIRM_APPROVED=1` |
| Configs | `paper1-post-training/configs/pt_n3_sft.yaml`, `pt_n4_grpo_{uni,dyn,anchor}.yaml` |
| Results | `results/PT_N1_failure_mechanisms.json`, `PT_N2_audit.json`, `PT_N_freeze.json`, `PT_N_comparison.json`, `PT_N4G_freeze.json`, `PT_N4G_comparison.json`, `PT_N4G_posthoc_threshold.json` (post-hoc), `PT_N7A_diagnostics.json`, `PT_N7B_freeze.json`, `PT_N7B_analysis.json`, `PT_N7E_large_k.json`, `PT_N8_audit.json`, `PT_N8_power.json` |
| Figures | `reports/figures/pt_n_*.svg`, `pt_n4g_{tool_acc_vs_k,nocall_acc_vs_k,signal,reward,dev_vs_gpu_time}.svg`, `pt_n7_{call_rate_vs_accuracy,transitions,tool_vs_nocall,error_by_k,decoupled_architecture}.svg`, `pt_n7b_{matched_call_rate,call_pr,risk_coverage,forced_choice_vs_k,calibration_vs_posttraining,combined_router,large_k_failure}.svg` |
| Manifests | `data/manifests/derived/pt_n2.json`, `pt_n2_inputs.json`, `pt_n4g.json` (window n4g: start / adapter / pool / code hashes, selections), `pt_n7b.json` (window n7b: checkpoint hashes, requests, downtime), `pt_n8.json` (N2-confirm2 build; data gitignored and sealed) |

## Paper 1 Unified Tool Routing Benchmark (D-093)

| Item | Path |
|---|---|
| Canonical directory | `paper1-post-training/benchmark/`: README (policy, protocols, metrics, reproduction), `manifests/utrb_v1.json` (primary benchmark), `manifests/human_validation_packet.json` (deferred), `registry/models.json`, `registry/predictions.json`, `tables/*.md` |
| Code | `paper1-post-training/benchmark/utrb_{common,audit,build,registry,coverage,compare,quality,validate,tables}.py`; tests `tests/test_utrb.py` |
| Results | `results/UTRB_inventory.json`, `UTRB_contamination.json`, `UTRB_coverage.json`, `UTRB_comparison.json`, `UTRB_quality.json` |
| Reports | `reports/PT_unified_dataset_inventory.md`, `PT_unified_benchmark_design.md`, `PT_unified_contamination_audit.md`, `PT_unified_model_registry.md`, `PT_unified_prediction_coverage.md`, `PT_unified_comparison.md`, `PT_unified_inference_plan.md`, `PT_N9_reassessment.md` |
| GPU | `scripts/gpu/plans/utrb_w1.plan` (+ `_jobs.txt`; executed D-094) |
| D-095 final confirmation | freeze `results/PT_confirm2_freeze.json` (+ `_addendum.json`); analysis `results/PT_confirm2_analysis.json`; code `paper1-post-training/benchmark/confirm2_{freeze,analyze,figures}.py`; plan `scripts/gpu/plans/confirm2_w1.plan` (+ `_jobs.txt`); figure `reports/figures/confirm2_primary.svg`; report `reports/PT_final_confirmation_results.md`; manuscript `paper1_evidence_update_v0.4_2026-12-26.md`; manifest `data/manifests/derived/pt_n8_confirm2_file.json`; Kimi run `bedrock-runtime/results/tool_routing/20261226T155603Z-57d126` (sanitized aggregates) |
| D-094 completion | code `utrb_{cpu_baselines,embed_cpu,efficiency,failures,figures}.py`; results `results/UTRB_efficiency.json`, `UTRB_failures.json`; manifests `utrb_v1_supplementary.json`, `utrb_embeddings.json`; tables `utrb_v1_{primary,forced_choice,multiseed,efficiency}.md`; figures `reports/figures/utrb_*.svg`; reports `PT_unified_inference_results.md`, `PT_unified_frontier_comparison.md`, `PT_unified_efficiency_analysis.md`, `PT_unified_failure_analysis.md`, `PT_final_confirmation_plan.md`; manuscript `paper1-post-training/manuscript/paper1_evidence_update_v0.3_2026-12-26.md`; Kimi run in the bedrock-runtime repo (`results/tool_routing/20261226T142833Z-380984`, sanitized aggregates only) |

## Paper 1 N9: semantic tool discrimination (D-092, prepared; not run)

| Item | Path |
|---|---|
| Reports | `reports/PT_N9A_literature_novelty_review.md`, `PT_N9B_distractor_density_dataset.md`, `PT_N9C_training_methodology.md`, `PT_N9D_experimental_controls.md`, `PT_N9E_technical_feasibility.md`, `PT_N9F_evaluation_protocol.md`, `PT_N9G_preregistered_pilot_plan.md`, `PT_N9_research_decision.md` |
| Data code | `paper1-post-training/data/pt_n9_build.py` (seed 92001), `pt_n9_relations.py` (rule-based functional relations), `pt_n9_audit.py`; data in `data/processed/pt/n9/` (gitignored; `diag.jsonl` sealed until the freeze) |
| Training | `paper1-post-training/train/pt_n9_losses.py` (packed teacher-forced scoring, softmax CE), `pt_n9_train.py`, `pt_n9_make_inputs.py`; configs `paper1-post-training/configs/pt_n9_{e1,e1w,e2,e3}.yaml` |
| Evaluation | `paper1-post-training/eval/pt_n9_score.py`, `pt_n9_pack_check.py`, `pt_n9_power.py`, `pt_n9_analyze.py` (`--select` freeze, registered analysis); `pt_eval.py` (N9 splits; refuses `pt/n9/diag` without `PT_N9_DIAG_COLLECT=1`) |
| GPU (not launched) | `scripts/gpu/pt_n9_preflight.sh`; plans `scripts/gpu/plans/pt_n9_w1.plan`, `pt_n9_w2.plan`, `pt_n9_w3.plan` (+ `_jobs.txt`) |
| Results / manifests | `results/PT_N9_audit.json`, `PT_N9_power.json`, `PT_N9_confirm2_exclusions.json`; `data/manifests/derived/pt_n9.json`, `pt_n9_inputs.json` |
| Tests | `tests/test_pt_n9.py` (needs torch + transformers; the node pins transformers 4.57.6) |

## S0: skill-first roadmap preparation (D-096)

| Item | Path |
|---|---|
| Reports | `reports/S0_skill_optimization_literature_review.md`, `S0_related_work_comparison_matrix.md`, `S0_skill_definition_and_scope.md`, `S0_research_gap_analysis.md`, `S0_cross_model_transfer_design.md`, `S0_skill_interference_analysis_plan.md`, `S0_controlled_experiment_design.md`, `S0_production_routing_architecture.md`, `S0_dataset_and_contamination_plan.md`, `S0_paper2_continual_skill_learning.md`, `S0_research_decision.md` |
| Code | `paper1-post-training/skills/s0_pool_audit.py` (CPU; counts only) |
| Results | `results/S0_pool_audit.json` |
| Tests | `tests/test_s0.py` |
