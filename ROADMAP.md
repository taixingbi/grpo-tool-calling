# Roadmap

## Current roadmap (D-096, 2026-12-26): skill-first tool routing

Skill optimization (prompts, tool descriptions, routing skills) is studied **before** further model post-training. Post-training is considered where skill-level optimization reaches measurable limits. All completed SFT, GRPO, retrieval and frontier-model results are preserved as evidence and baselines. Skill optimization is **not** assumed to be superior.

| Unit | Scope | Status |
|---|---|---|
| Baseline — Tool Routing Benchmark | BM25, bge-m3, hybrids, Qwen base models, Kimi K3.1, UTRB-v1, confirm2 | complete; preserved |
| **Paper 1 (working) — Skill optimization vs model post-training for tool routing** | can skill optimization improve a frozen small LM, recover SFT's gain or add to it; do skills transfer across models and survive model changes; which errors need post-training | **S0 preparation done (D-096):** verified literature review, controlled design, transfer / interference / architecture plans, dataset audit. **CONDITIONAL GO** for a minimum pilot, **awaiting approval** ([S0_research_decision.md](reports/S0_research_decision.md)). The completed post-training study (below) is its post-training half |
| **Paper 2 (working) — Continual skill learning in non-stationary agent environments** | frozen model; skill creation / refinement / interference / removal; regression prevention, validation and rollback; tool, query, workflow and model changes | literature and dataset investigation only ([S0_paper2_continual_skill_learning.md](reports/S0_paper2_continual_skill_learning.md)); **not started** |

**Archived directions:**
- the earlier Paper 2 plan, "Online Continual Learning for Tool Routing" ([PAPER2_roadmap.md](reports/PAPER2_roadmap.md));
- the post-training study, D-073 to D-095.

Both are kept as they are.

## Previous roadmap (D-072, 2026-12-25; superseded by D-096, kept for the record)

| Unit | Scope | Status |
|---|---|---|
| Baseline — Tool Routing Baseline (formerly Paper 1) | routing benchmark; BM25 / embedding / frozen-LLM routing; NO_CALL calibration; position bias; scalability; exploratory hybrids; latency and cost | **Complete** (D-071): [BASELINE_final_summary.md](reports/BASELINE_final_summary.md). Frontier-model comparison added as a descriptive baseline (D-080; outcome C: not solved): [BASELINE_frontier_model.md](reports/BASELINE_frontier_model.md), [BASELINE_research_decision.md](reports/BASELINE_research_decision.md) |
| **Paper 1 — Tool Routing Post-Training with SFT and GRPO** (formerly Paper 2) | base vs SFT vs GRPO vs SFT → GRPO on an independent single-decision routing partition (seen / unseen tools, unseen request families, hard distractors, NO_CALL) | **Active** (D-073 onward). First cycle complete (D-076): S1 SFT pass (+9.75 pp), S2 GRPO pass (+5.65 pp), S3 SFT → GRPO fail (−0.15 pp), S4 generalization pass. Replication done (D-078 / D-079): 3 seeds, fresh confirm split, compute matching ([PT_replication_summary.md](reports/PT_replication_summary.md)). **Paused** (D-079): Granite, longer GRPO and further training wait for the frontier-model Baseline comparison and the user's decision. [PT_progress.md](reports/PT_progress.md). PT-F evaluation round (D-081): [PT_final_evidence_summary.md](reports/PT_final_evidence_summary.md), [manuscript outline](reports/PT_manuscript_outline.md); paired Kimi comparison done (D-082): SFT matches Kimi on standard routing at ≈ 480× lower cost; Kimi leads on hard distractors and large registries (D-083); manuscript v0.1 archived; methodological phase N1–N6 (D-084 to D-088): hard-negative SFT = abstention trade-off; registered GRPO pilot complete (D-088): GRPO shifts the call threshold (tool +3–4 pp, NO_CALL −5 to −8 pp), dynamic sampling / anchoring = uniform; gates G2 / G3 fail → **NO-GO** for difficulty-aware GRPO; N7 decision-decoupling diagnostic (D-089, CPU only): GRPO = calibration; hard-negative SFT improves call detection, not discrimination; N7-B executed (D-090): discrimination equal across SFT / hard-negative / GRPO; combined routers +0.4 pp → **NO-GO** for decision decoupling (D-091); N2-confirm2 (610 requests) built and sealed; manuscript research update v0.2 + claim-to-evidence table; optional discrimination pilot (Hypothesis B / D) awaiting approval ([PT_N8_research_decision.md](reports/PT_N8_research_decision.md)); **N9 preparation (D-092, CPU only):**
- controlled-density data and a sealed diag set;
- E1 / E1w / E2 (/ E3) trainer, packed scorer and preregistered criteria;
- **CONDITIONAL GO**; GPU pilot (≈ 1.2 GPU-h + two 30–40 min inference windows) prepared ([PT_N9_research_decision.md](reports/PT_N9_research_decision.md)); **unified benchmark (D-093):**
- permanent evaluation policy;
- **UTRB-v1** fixed primary benchmark;
- registry, coverage and identical-item comparison;
- N9 **paused** / not justified;
- minimum missing inference (one ≈ 35 min window + 7B on the shared service + optional Kimi ≈ $19) **awaiting approval**, then a method / protocol freeze and confirm2 ([PT_unified_inference_plan.md](reports/PT_unified_inference_plan.md)); **UTRB-v1 completed (D-094):**
- 30 methods and baselines, including the 7B and Kimi;
- tables and figures ([PT_unified_comparison.md](reports/PT_unified_comparison.md));
- N9 still paused;
- **final confirmation done (D-095):** C1 confirmed; C2 reversed; C3 small call-shift gain; C4 / C5 no difference ([PT_final_confirmation_results.md](reports/PT_final_confirmation_results.md));
- **next:** manuscript drafting from evidence v0.4, after review (no further experiments planned) |
| Paper 2 — Online Continual Learning for Tool Routing (formerly Paper 3) | feedback, online updates, new tools, drift, forgetting, regression prevention | Planned, **not started**: [PAPER2_roadmap.md](reports/PAPER2_roadmap.md) |

Naming map: [reports/MIGRATION_MAP.md](reports/MIGRATION_MAP.md). Repository index: [REPOSITORY_INDEX.md](REPOSITORY_INDEX.md).

## Archived: Historical Agent Execution Research (Phases 0–4H)

Historical research outside the Paper 1 scope. Preserved unchanged and reproducible. Each phase below was started only after the previous one had been reviewed and approved.

| Phase | Scope | Status | Gate to next phase |
|---|---|---|---|
| **P0** Setup & dataset audit | repo, env, infra inventory, dataset audit, canonical schema, adapters, validation tests | **Done** (approved) | n/a |
| **P1** Baseline evaluation | xLAM real-data audit; evaluator + official-scorer validation; frozen BFCL splits; base-model BFCL baseline; error analysis; BFCL multi-turn investigation | **Done** (approved) | n/a |
| **P2** SFT | no-tool source audit; cleaned/decontaminated pools; assistant-only masking; 20-step smoke; E0–E4 ratio ablation on **dev**; 20k scale-up; pre-registered holdout + confirmatory comparison | **Done** (approved) | n/a |
| **P3** Executable environment | 15 synthetic tools, 31 task families, 1,074 grouped-split tasks, execution-grounded validators, 12 quality gates; base vs E2; BFCL multi-turn with a safe executor; reward interface; general-capability baseline | **Done** (approved) | n/a |
| **P4** Execution-grounded GRPO | reward R1–R3 + calibration; learning-signal analysis; multi-turn GRPO with unit tests; arms A–F (Base/E2 ± GRPO, execution SFT ± GRPO) 40-step pilots; dev selection; one same-window holdout + regression evaluation | **Done, awaiting review**: [P4D_training_results.md](reports/P4D_training_results.md) | D-049: NO-GO for scaling as configured; targeted fixes first |
| **P4-E** Balanced Execution SFT + GRPO | over-calling diagnosis; 600 balanced verified demonstrations (10/20/30% no-tool); frozen confirmatory set; reward R4 + calibration; 2 SFT rounds (Phase 2 replay); GRPO from E2 (fallback) and from the selected SFT; one final window | **Done, awaiting review**: [P4E_final_comparison.md](reports/P4E_final_comparison.md) | D-057: NO-GO for GRPO / scale-up; fix out-of-format over-calling first |
| **P4-F** Invocation & termination calibration | CPU root cause (harness ruled out; training-data cause); 786 verified corrective demos in 2 prompt formats; frozen dev/confirm suites (env ×2 formats, GSM8K-with-tools executed, BFCL MT even/odd); T1/T2/T3 ×2 seeds from s20w; pre-registered gates; one final window; no GRPO | **Done, awaiting review**: [P4F_final_comparison.md](reports/P4F_final_comparison.md) | D-060: NO-GO for GRPO from P4-F checkpoints; termination fixed but execution skills and unseen-tool generalization regress |
| **P4-G** Information-sufficiency controller | CPU trace taxonomy and decision-state analysis; independent P4-G dev/confirm sets (12 new families, 4 new tools) and overlap audit; controllers C0–C4 (guard, frozen judge, hybrid, oracle); offline replay screening; one live window; no training | **Done, awaiting review**: [P4G_final_comparison.md](reports/P4G_final_comparison.md) | D-062: NO-GO for GRPO; guard removes loops but no reliable success gain; judge fails; consolidate for a paper |
| **P4-H** Semantic arguments & clarification | CPU semantic failure analysis (timezone erratum reproduced); three disjoint synthetic record domains (train / dev / confirm); 16 contrastive families; H1 / H2 (3 seeds) from T3s43, H3 from s20w; fresh external subsets; controller last-turn fix | **Done, archived**: [P4H_final_comparison.md](reports/P4H_final_comparison.md) | D-067: +32 pp in-family (11 / 12 gates; clarification gate failed; not seed-stable); little transfer to other task logic; line archived (D-065) |
| ~~P5~~ Feedback loop | superseded by Paper 3 (D-065) | Not started | needs approval |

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

## Phase 4 results at a glance

| | |
|---|---|
| Pooled holdout task success (n = 402, same window) | Base 36.6, E2 32.3, C 37.6, **D 38.8**, E 30.9, F 33.3 |
| Arm vs its start, holdouts | C +1.0 (n.s.); **D +6.5 [+0.5, +12.9], p < 0.001**; E −1.5 (n.s.); F +2.5 (n.s.) |
| Arm vs its start, dev (selection set) | C +9.4, D +7.8, E −6.3, F +6.8 |
| Pre-registered pilot criteria (5) | no arm passes all; F 4/5, D 3/5, C 2/5, E 2/5 |
| Unreachable families (C1/C2/G1/G6) | 0 for every GRPO-only arm (also 0 successes in training); E/F solve C1, G1, G6 on holdout_id (16–19/24); C2 never |
| Incorrect refusals (holdouts) | E2 33.1 → D 19.1; E/F ~3–7 |
| Regression vs start (D-045) | C, D, F none; **E material** (BFCL ST −24.3, MT −4.3 pp) |
| GPU | 7 windows, 19,693 s downtime in total, all restores verified; GRPO 102–114 s/step, ≤ 14.9 GB reserved |

## Phase 4-E results at a glance

| | |
|---|---|
| Confirmatory task success (n = 402, same window) | Base 35.1, E2 30.8, D 37.8, E 33.6, F 36.3, ge010 33.3, s20 48.0, **s20w 57.0**, **gs030 56.2**, gs010 56.5 |
| Balanced SFT vs E2 (confirm) | **+26.1 pp [+14.0, +38.4]**; unseen tools +42.2, unseen families +13.3 |
| GRPO vs its start (confirm) | from s20w −0.75 [−3.0, +1.0]; from E2 +2.5 (stopped at step 15, 0 target successes) |
| Multi-step / recovery / incorrect refusals (confirm) | E2 14.8 / 0 / 32.8 → s20w 35.2 / 64.9 / 1.9 |
| Unnecessary calls, no-tool tasks (confirm) | E2 0, E 87.5, **s20w 37.5** |
| Regression vs E2 (D-045) | BFCL ST −2.3 (ok); **BFCL MT −3.75 (material)**; GSM8K/IFEval/NQ ok; GSM8K-with-tools 46 → 0 |
| GPU | 4 windows, 14,426 s downtime, all restores verified |

## Phase 4-F results at a glance

| | |
|---|---|
| Dev gates (D-058) | No candidate passes all 9; T3s43 best (7/9), selected as "best failing" (D-059) |
| Env confirm success, env / plain (n = 402 each) | E2 30.8 / 42.3, s20w 55.7 / 54.0, gs030 56.0 / 51.0, T3 52.2 / 47.5, **T3s43 51.5 / 47.8** |
| T3s43 vs s20w (confirm) | env −4.2 [−14.6, +5.7]; plain −6.2 (p = 0.005); unseen tools 62.2 → 30.0; multi-step 32.8 → 19.7 |
| Termination (T3s43 vs s20w) | BFCL MT force-quit 76.0 → **18.0**; MT acc 1.25 → 4.50; env repeat-after-success 52.8 → 3.1; premature 12.3 → 26.4 |
| Invocation | GSM8K-with-tools exec 10.4 → **60.0** (E2 62.8); unnecessary calls 33.3 → 33.3 (F2 template not covered) |
| Regression (D-045) | vs s20w: **GSM8K −8.5 (material, seed-dependent)**; vs E2: **BFCL ST −5.0 (material)**; IFEval/NQ ok |
| Confirmatory gates (reported only) | T3s43 3/9, T3 2/9 |
| GPU | 2 windows, 9,732 s downtime, all restores verified |

## Phase 4-G results at a glance

| | |
|---|---|
| Independence (P4-G vs all earlier sets) | 0 exact, 0 shared-template, 0 near-duplicate prompts; 4 new tools. P4-F confirm vs P3 holdouts: 148 exact, 343/402 shared templates |
| P4-G confirm success (n = 288, env) | s20w C0 20.5, C1 24.3, C2 20.1, C3 26.7, C4 (oracle) 30.2, T3s43 44.8 |
| C1 guard vs C0 | confirm +3.8 [−4.2, +14.6]; dev −3.6 (p = 0.039); P4-F 0.0; repeats 67.7 → 0 per 100; BFCL MT force-quit 74 → 26%; gates 8/8 |
| Judge (C2) | stop/continue accuracy 56.7%, objection precision 34%; premature +8.3 pp; latency +240%; gates 5/8 |
| Policy decision accuracy (stop/continue) | s20w 85% (P4-F templates) → 48% (P4-G); T3s43 85% → 77% |
| GPU | 1 window, 2,143 s downtime, restore verified |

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
| P4 (CPU) | `p4-calibrate`, `p4-data`, `grpo-test`, `p4-deploy`, `grpo-eval` |
| P4 (GPU windows) | `p4-window-signal`, `grpo-smoke`, `grpo-pilot`, `grpo-final` |
| P5 | `feedback-simulation`, `report` |

Targets for later phases fail with "not implemented yet" until their phase is built.
