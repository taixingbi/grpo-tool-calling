# Naming migration map (D-072, 2026-12-25)

Logical names changed; **no file, experiment ID, decision record, hash or Git history was rewritten**. Old identifiers
remain valid inside historical documents. Read them through this table.

## Research units

| Old name (D-065 to D-071) | New name (D-072) | Status | Home |
|---|---|---|---|
| Phases 0–4H, "agent-execution line" | **Historical Agent Execution Research** | complete, archived | [archive/historical-agent-execution/](../archive/historical-agent-execution) |
| Paper 1 — Specialized Tool Routing | **Baseline — Tool Routing Baseline** | complete, preparatory (not a paper) | [baseline/](../baseline), code in `paper1-tool-routing/` |
| Paper 2 — Tool-routing post-training | **Paper 1 — Tool Routing Post-Training with SFT and GRPO** | **active** | [paper1-post-training/](../paper1-post-training) |
| Paper 3 — Online continual learning | **Paper 2 — Online Continual Learning for Tool Routing** | planned, not started | [paper2-online-continual-learning/](../paper2-online-continual-learning) |

## Identifiers

| Old identifier | Meaning under the new names | Notes |
|---|---|---|
| P1-A, P1-B, P1-C, P1-D, P1-E0 … P1-E5 | Baseline experiments | IDs kept unchanged in reports, scripts and decisions |
| `reports/P1*_*.md`, `reports/PAPER1_*.md` | Baseline reports | banner added to `PAPER1_*.md` |
| `results/P1_routing_comparison.json`, `results/P1E_*.json` | Baseline results | unchanged |
| `paper1-tool-routing/` | Baseline code | name kept (D-070 pins code hashes by path) |
| "Paper 2 reservation" (`bench/paper2_reserved_pids.json`, tool-name group hash ≥ 85) | reserved data for the new **Paper 1** | **partially exposed**: 664 P1-B confirm + 278 dev family items showed reserved-group tool names (D-069). The new Paper 1 partition is rebuilt from scratch (D-073) |
| `data/processed/paper1/` | Baseline data products | unchanged; Paper 1 data lives in `data/processed/pt/` |
| P0 … P4H report and decision IDs | Historical Agent Execution Research | unchanged |
| **PT-*** (new) | Paper 1 post-training experiments | PT-A data audit, PT-B protocol, PT-C base, PT-D SFT, PT-E GRPO |
| `reports/PT_*.md`, `results/PT_*.json` (new) | Paper 1 reports and results | |

## Why nothing was physically moved

- **Frozen hashes:** the Baseline freeze (`results/P1E_protocol_freeze.json`) and D-070 pin analysis-code sha256 by path.
- **Self-locating scripts:** the scripts compute their repository root from their own location.
- **Path references:** tests, historical commands and the decision records refer to the current paths.

Moving files would have broken reproduction and provenance without adding information. Logical homes are index directories that point to the files.
