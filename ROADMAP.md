# Roadmap

Each phase starts only after the previous one has been reviewed and approved. Status as of 2026-12-22.

| Phase | Scope | Status | Gate to next phase |
|---|---|---|---|
| **P0** Setup & dataset audit | repo, env, infra inventory, dataset audit, canonical schema, adapters, validation tests | **Done (xLAM audit blocked on HF access)** | xLAM terms accepted and audit rerun; Phase 1 plan approved |
| **P1** Baseline evaluation | eval framework, frozen splits, base-model metrics on BFCL v4 (+ xLAM holdout) | Planned: [`reports/P1_baseline_plan.md`](reports/P1_baseline_plan.md) | baseline reviewed; GPU window approved |
| **P2** SFT | LoRA SFT on audited xLAM (+ no-tool companion); 500 → 5k → 20k → full | Not started | SFT beats base on the frozen holdout, and the gain is not only formatting |
| **P3** Executable environment | 10–15 deterministic synthetic personal/enterprise tools, state, validators, failures/cost/latency | Not started | environment validation report; execution baseline |
| **P4** GRPO | reward design + calibration, E1–E6 reward ablations from the SFT checkpoint | Not started | holdout improvement (not only training reward) |
| **P5** Feedback loop | simulated deployment, feedback validation, iterative SFT/GRPO, regression checks | Not started | n/a |
| Final | experiment matrix A–G, robustness (5–100 tools), statistics with ≥3 seeds | Not started | n/a |

## Make targets by phase

| Phase | Targets |
|---|---|
| P0 (implemented) | `setup`, `test`, `dataset-download`, `dataset-audit`, `docker-cpu` |
| P1 | `dataset-prepare`, `baseline-smoke`, `baseline-pilot`, `baseline-full` |
| P2 | `sft-smoke`, `sft-pilot`, `sft-eval` |
| P3 | `environment-test` |
| P4 | `grpo-smoke`, `grpo-pilot`, `grpo-eval` |
| P5 | `feedback-simulation`, `report` |

Targets for later phases fail with "not implemented yet" until their phase is built.
