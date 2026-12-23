# Roadmap

Each phase starts only after the previous one has been reviewed and approved. Status as of 2026-12-22 (end of Phase 2).

| Phase | Scope | Status | Gate to next phase |
|---|---|---|---|
| **P0** Setup & dataset audit | repo, env, infra inventory, dataset audit, canonical schema, adapters, validation tests | **Done** (approved) | n/a |
| **P1** Baseline evaluation | xLAM real-data audit; evaluator + official-scorer validation; frozen BFCL splits; base-model BFCL baseline; error analysis; BFCL multi-turn investigation | **Done** (approved) | n/a |
| **P2** SFT | no-tool source audit; cleaned/decontaminated pools; assistant-only masking; 20-step smoke; E0–E4 ratio ablation on **dev**; 20k scale-up; pre-registered holdout + confirmatory comparison | **Done, awaiting review**: [P2_sft_evaluation.md](reports/P2_sft_evaluation.md) | Phase 3 approved (D-032 recommends GO) |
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

## Phase 2 results at a glance

| | |
|---|---|
| Final SFT model | E2: LoRA r16, 5,000 rows (4,750 xLAM + 250 When2Call), 312 steps; chosen on dev by the pre-registered rule |
| Official BFCL accuracy, frozen holdout | **75.4%** [73.9, 76.9] vs 70.0% for the base model in the same window: **+5.4 pp** [+4.1, +6.6], p = 2.4e-16 |
| Where the gain comes from | no-tool +15.7 pp; tool-required +0.5 pp (n.s.); argument-value accuracy flat (target missed) |
| Invocation precision / recall | 0.840 / 0.980 → 0.897 / 0.970 |
| Pilot ablation (dev) | xLAM only −13.7 pp; 5% +5.7; 10% +6.0 (tool-required −1.5); 20% +2.7 (tool-required −6.3); 20k rows = 5k rows |
| Confirmatory set (Java/JS/live_relevance, n = 166) | +1.8 pp [−0.6, +4.8], inconclusive |
| GPU | 5 windows, 9,953 s of shared-service downtime in total, all restores verified; 3.0–3.3 s/step, 13.6–22.9 GB reserved |

## Make targets by phase

| Phase | Targets |
|---|---|
| P0 | `setup`, `test`, `dataset-download`, `dataset-audit`, `docker-cpu` |
| P1 (CPU) | `setup-bfcl`, `splits-freeze`, `prompts-render`, `scorer-validate`, `baseline-fetch`, `baseline-score` |
| P1 (GPU host) | `gpu-deploy`, `gpu-window-open` (**needs approval**), `baseline-smoke`, `baseline-pilot`, `baseline-full`, `gpu-window-close` |
| P2 (CPU) | `dataset-prepare`, `p2-deploy`, `sft-eval` (+ `scripts/p2_final_compare.py`) |
| P2 (GPU host) | `sft-smoke`, `sft-pilot`, `sft-20k` (each **needs approval**: one consolidated window, restored by trap + watchdog) |
| P3 | `environment-test` |
| P4 | `grpo-smoke`, `grpo-pilot`, `grpo-eval` |
| P5 | `feedback-simulation`, `report` |

Targets for later phases fail with "not implemented yet" until their phase is built.
