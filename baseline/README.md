# Baseline — Tool Routing Baseline (complete)

**Formerly "Paper 1"** (renamed in D-072). This is **preparatory work, not a standalone paper**. It defines the routing task, the data sources and the frozen-model, lexical and embedding reference points that the current Paper 1 (post-training) builds on. It is complete and is **not** being expanded; in particular, hybrid routing is not extended further.

**Task:** user request + candidate tools (Tool ID, name, description) → exactly `NO_CALL` or one candidate Tool ID. No arguments, no execution.

## Where things are

| Component | Location | Notes |
|---|---|---|
| Code | [`paper1-tool-routing/`](../paper1-tool-routing) | The directory keeps its original name on purpose: the D-070 freeze pins analysis-code sha256 by path, and every Baseline report quotes commands with this path. Its contents are frozen. |
| Data build | `paper1-tool-routing/scripts/p1a_convert_audit.py`, `p1b_build.py`, `p1e_build.py`, `p1e_xdomain.py` | Outputs under `data/processed/paper1/` (gitignored); freeze records in `data/manifests/derived/paper1_bench.json` and `paper1e_bench.json` |
| Results | [`results/P1_routing_comparison.json`](../results/P1_routing_comparison.json), [`results/P1E_comparison.json`](../results/P1E_comparison.json), [`results/P1E_protocol_freeze.json`](../results/P1E_protocol_freeze.json) | Aggregates only |
| Decisions | D-065 (reset), D-066, D-068 (P1-A to P1-D), D-069 to D-071 (P1-E) | [DECISIONS.md](../DECISIONS.md) |
| Final summary | [reports/BASELINE_final_summary.md](../reports/BASELINE_final_summary.md) | |

## Reports (old experiment IDs are kept)

| ID | Topic | Report |
|---|---|---|
| P1-A | dataset audit | [P1A_dataset_audit.md](../reports/P1A_dataset_audit.md) |
| P1-B | benchmark design and independence | [P1B_benchmark_design.md](../reports/P1B_benchmark_design.md), [P1B_independence_audit.md](../reports/P1B_independence_audit.md) |
| P1-C | baselines | [P1C_baseline_results.md](../reports/P1C_baseline_results.md) |
| P1-D | robustness | [P1D_routing_robustness.md](../reports/P1D_routing_robustness.md) |
| — | latency and cost | [P1_production_efficiency.md](../reports/P1_production_efficiency.md), [P1_progress_report.md](../reports/P1_progress_report.md) |
| P1-E0 | fresh sets, label quality | [P1E_evaluation_independence.md](../reports/P1E_evaluation_independence.md), [P1E_label_quality_audit.md](../reports/P1E_label_quality_audit.md) |
| P1-E1 to E5 | NO_CALL calibration, native format, position, hybrid, cross-domain, cost | `reports/P1E_*.md` |
| — | final comparison, outline and limitations (written when this was "Paper 1") | [P1E_final_comparison.md](../reports/P1E_final_comparison.md), [PAPER1_OUTLINE.md](../reports/PAPER1_OUTLINE.md), [PAPER1_LIMITATIONS.md](../reports/PAPER1_LIMITATIONS.md) |

The Baseline's open conditions (human label audit, second model family) carry over to Paper 1 as limitations, not as Baseline work items.
