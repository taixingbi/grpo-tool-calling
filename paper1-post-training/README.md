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
