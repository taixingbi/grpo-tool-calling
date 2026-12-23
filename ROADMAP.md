# Roadmap

Each phase starts only after the previous one has been reviewed and approved. Status as of 2026-12-23 (end of Phase 3).

| Phase | Scope | Status | Gate to next phase |
|---|---|---|---|
| **P0** Setup & dataset audit | repo, env, infra inventory, dataset audit, canonical schema, adapters, validation tests | **Done** (approved) | n/a |
| **P1** Baseline evaluation | xLAM real-data audit; evaluator + official-scorer validation; frozen BFCL splits; base-model BFCL baseline; error analysis; BFCL multi-turn investigation | **Done** (approved) | n/a |
| **P2** SFT | no-tool source audit; cleaned/decontaminated pools; assistant-only masking; 20-step smoke; E0–E4 ratio ablation on **dev**; 20k scale-up; pre-registered holdout + confirmatory comparison | **Done** (approved) | n/a |
| **P3** Executable environment | 15 synthetic tools, 31 task families, 1,074 grouped-split tasks, execution-grounded validators, 12 quality gates; base vs E2; BFCL multi-turn with a safe executor; reward interface; general-capability baseline | **Done, awaiting review**: [P3_execution_baseline.md](reports/P3_execution_baseline.md) | D-042 recommends a conditional GO |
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

## Phase 3 results at a glance

| | |
|---|---|
| Environment | 15 allowlisted synthetic tools; 31 families; pilot 80 + full 1,074 tasks; all 12 gates pass; oracle 100%, random 0.5% |
| Holdout task success (n = 402) | base **37.3%**, E2 **32.1%**: −5.2 pp [−9.2, −1.5], p = 0.011 (template-cluster CI [−13.6, +2.8]) |
| What SFT changed | unnecessary calls on no-tool tasks 33% → 8%; schema validity 86% → 97%; spurious refusals 27 → 163 (of 966 tool tasks) |
| Shared weaknesses | multi-step chaining (C1/C2/C4 0%), transient-failure recovery 0%, invented optional filters |
| BFCL v4 multi-turn (800) | base 3.5%, E2 4.9% (+1.4 pp, scenario-cluster CI [+0.4, +2.6]) |
| General capability | GSM8K 82.5 → 75.5% (p = 0.016); IFEval −2.7, NQ +2.5 (n.s.) |
| E2 train sampling (T = 1, n = 4) | 40% of tasks mixed; pass@1 36%, pass@4 57%; C1/C2/G1/G6 all-fail |
| GPU | 2 windows, 1,076 s of shared-service downtime, both restores verified |

## Make targets by phase

| Phase | Targets |
|---|---|
| P0 | `setup`, `test`, `dataset-download`, `dataset-audit`, `docker-cpu` |
| P1 (CPU) | `setup-bfcl`, `splits-freeze`, `prompts-render`, `scorer-validate`, `baseline-fetch`, `baseline-score` |
| P1 (GPU host) | `gpu-deploy`, `gpu-window-open` (**needs approval**), `baseline-smoke`, `baseline-pilot`, `baseline-full`, `gpu-window-close` |
| P2 (CPU) | `dataset-prepare`, `p2-deploy`, `sft-eval` (+ `scripts/p2_final_compare.py`) |
| P2 (GPU host) | `sft-smoke`, `sft-pilot`, `sft-20k` (each **needs approval**: one consolidated window, restored by trap + watchdog) |
| P3 (CPU) | `p3-tasks`, `environment-test`, `p3-prepare`, `p3-deploy`, `p3-eval` |
| P3 (GPU host) | `p3-window-pilot`, `p3-window-full` (each **needs approval**) |
| P4 | `grpo-smoke`, `grpo-pilot`, `grpo-eval` |
| P5 | `feedback-simulation`, `report` |

Targets for later phases fail with "not implemented yet" until their phase is built.
