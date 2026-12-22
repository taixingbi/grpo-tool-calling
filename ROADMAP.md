# Roadmap

Each phase starts only after the previous one has been reviewed and approved. Status as of 2026-12-22.

| Phase | Scope | Status | Gate to next phase |
|---|---|---|---|
| **P0** Setup & dataset audit | repo, env, infra inventory, dataset audit, canonical schema, adapters, validation tests | **Done** (approved) | n/a |
| **P1** Baseline evaluation | xLAM real-data audit; evaluator + official-scorer validation; frozen BFCL splits; base-model BFCL baseline; error analysis; BFCL multi-turn investigation | **Done, awaiting review**: [P1_baseline.md](reports/P1_baseline.md) | baseline reviewed; Phase 2 approved |
| **P2** SFT | P2-A data prep (xLAM decontaminated + no-tool mix ablated on **dev**); P2-B 20-step smoke; P2-C 500 → 5k → 20k; P2-D frozen-holdout comparison | Not started | SFT beats base on the frozen holdout with paired tests; gains broken down as semantic vs formatting |
| **P3** Executable environment | 10–15 deterministic synthetic personal/enterprise tools, safe dispatch, per-rollout reset, failures/cost/latency; BFCL multi-turn frozen as evaluation | Not started; investigation in [P1_bfcl_multiturn_investigation.md](reports/P1_bfcl_multiturn_investigation.md) | environment validation report; execution baseline |
| **P4** GRPO | reward design + calibration, E1–E6 reward ablations from the SFT checkpoint | Not started | holdout improvement (not only training reward) |
| **P5** Feedback loop | simulated deployment, feedback validation, iterative SFT/GRPO, regression checks | Not started | n/a |
| Final | experiment matrix A–G, robustness (5–100 tools), statistics with ≥3 seeds | Not started | n/a |

## Phase 1 results at a glance

| | |
|---|---|
| Official BFCL accuracy, frozen holdout (n = 3,175) | **70.3%** [68.7, 71.9] (native prompt); 70.8% (BFCL prompt) |
| Custom vs official scorer agreement | 99.998% (43,402 synthetic cases); 100% (6,950 real predictions) |
| Top failure types | unnecessary tool calls 41.7%, wrong argument values 40.2% |
| GPU window | 9 min 46 s service downtime; restored and verified |

## Make targets by phase

| Phase | Targets |
|---|---|
| P0 | `setup`, `test`, `dataset-download`, `dataset-audit`, `docker-cpu` |
| P1 (CPU) | `setup-bfcl`, `splits-freeze`, `prompts-render`, `scorer-validate`, `baseline-fetch`, `baseline-score` |
| P1 (GPU host) | `gpu-deploy`, `gpu-window-open` (**needs approval**), `baseline-smoke`, `baseline-pilot`, `baseline-full`, `gpu-window-close` |
| P2 | `dataset-prepare`, `sft-smoke`, `sft-pilot`, `sft-eval` |
| P3 | `environment-test` |
| P4 | `grpo-smoke`, `grpo-pilot`, `grpo-eval` |
| P5 | `feedback-simulation`, `report` |

Targets for later phases fail with "not implemented yet" until their phase is built.
