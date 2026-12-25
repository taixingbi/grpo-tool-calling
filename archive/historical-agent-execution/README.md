# Historical Agent Execution Research (Phases 0–4H) — archived

**Status:** complete and archived (D-065; renamed in D-072). Outside the current research scope. Nothing here is being
extended. Code, configs, reports and results were **not moved**: historical decision records, tests and reproduction
commands refer to their original paths, and moving them would break that provenance. This index says where each part is.

| Phase | Topic | Main reports | Code / configs | Key decisions |
|---|---|---|---|---|
| 0 | infrastructure, data audit, scorer | `reports/P0_*.md`, `P1_scorer_validation.md` | `scripts/download_data.py`, `scripts/dataset_audit.py`, `src/datasets/`, `src/evaluation/` | D-001 to D-010 |
| 1 | base-model tool-calling evaluation (BFCL etc.) | `reports/P1_baseline*.md`, `P1_error_analysis.md`, `P1_bfcl_multiturn_investigation.md`, `P1_gpu_execution.md` | `scripts/p1_evaluate.py`, `scripts/render_*` | D-011 to D-021 |
| 2 | tool-calling SFT (E2 etc.) | `reports/P2_*.md` | `src/training/sft_train.py`, `scripts/p2_*`, `configs/sft.yaml` | D-022 to D-031 |
| 3 | executable environment | `reports/P3_*.md` | `src/environment/`, `scripts/p3_*` | D-032 to D-041 |
| 4 | execution-grounded GRPO | `reports/P4*_*.md` (P4A–P4D) | `src/training/grpo_train.py`, `src/rewards/`, `configs/grpo.yaml` | D-042 to D-049 |
| 4-E | balanced execution SFT + GRPO | `reports/P4E_*.md` | `scripts/p4e_*`, `configs/p4e_*.yaml` | D-050 to D-057 |
| 4-F | invocation / termination calibration | `reports/P4F_*.md` | `scripts/p4f_*`, `configs/p4f_*.yaml` | D-058 to D-060 |
| 4-G | information-sufficiency controller | `reports/P4G_*.md` | `src/controller/`, `scripts/p4g_*` | D-061, D-062 |
| 4-H | semantic-argument SFT (closeout) | `reports/P4H_*.md` | `src/environment/p4h_*`, `scripts/p4h_*`, `configs/p4h_*.yaml` | D-063, D-064, D-067 |

Decision numbers are approximate ranges; [DECISIONS.md](../../DECISIONS.md) is authoritative.

**Drafts written for the agent-execution paper (historical, not current):**
- [PAPER_OUTLINE.md](../../reports/PAPER_OUTLINE.md)
- [PAPER_LIMITATIONS.md](../../reports/PAPER_LIMITATIONS.md)
- [REPRODUCIBILITY_CHECKLIST.md](../../reports/REPRODUCIBILITY_CHECKLIST.md)
- [PROJECT_FINAL_EVIDENCE_incomplete.md](PROJECT_FINAL_EVIDENCE_incomplete.md) (**incomplete**, never finished; do not cite)

**Checkpoints** (E2, d020, T-series, H-series) live only on gpu-node-1 under `~/grpo-tool-calling/ckpt/`. Their sha256 values are recorded in the phase reports and `results/*runs*/serve_*.weights_sha256`. No weights are in the repository.

**Relation to current work:** historical SFT checkpoints were trained on xLAM / When2Call data. They are *contaminated* references for routing and are not used as Paper 1 starting points. Paper 1 trains from the pinned base model.
