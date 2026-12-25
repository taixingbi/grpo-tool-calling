# Repository index

| Research unit | Status | Index | Code | Reports | Results | Decisions |
|---|---|---|---|---|---|---|
| **Paper 1 — Tool Routing Post-Training (SFT, GRPO)** | **active** | [paper1-post-training/README.md](paper1-post-training/README.md) | `paper1-post-training/` (imports `paper1-tool-routing/routing/` read-only; reuses `src/training/sft_train.py`, `src/training/grpo/loss.py`) | `reports/PT_*.md` | `results/PT_*.json`; per-run outputs in `results/pt_runs/` (gitignored) | D-072 onward |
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
| Manuscript | `paper1-post-training/manuscript/archive/paper1_draft_v0.1_2026-12-25.md` (archived v0.1) |
