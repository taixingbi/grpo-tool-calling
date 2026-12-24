# Phase 4-H — final comparison and closeout (archived)

**Status: concluded and archived (D-065, D-067).** Phase 4-H was the last planned training experiment of the agent-execution line. While its second GPU window was running, the research direction was reset to Paper 1 (specialized tool routing). The running window was allowed to finish, and the phase is closed with this single record.

The planned per-topic reports are consolidated here instead of being written separately:

| Planned report | Replaced by |
|---|---|
| `P4H_sft_results`, `P4H_seed_stability`, `P4H_capability_drift`, `P4H_gpu_execution` | sections of this report |
| `PROJECT_FINAL_EVIDENCE`, `PAPER_OUTLINE` (agent-execution paper) | the Paper 1 roadmap supersedes them (D-065); drafts are kept as written |

**Inputs:**
- design, data and audit: [P4H_failure_analysis.md](P4H_failure_analysis.md), [P4H_dataset_design.md](P4H_dataset_design.md), [P4H_independence_audit.md](P4H_independence_audit.md);
- pre-registration: D-063 / D-064;
- numbers: [`results/P4H_comparison.json`](../results/P4H_comparison.json) (`scripts/p4h_compare.py`).

## Runs (all from frozen starting points, P4-F LoRA recipe, 60 steps)

| Run | Start | Data | Seed | Train s | s / step | Peak reserved | Final val loss | Reload argmax agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|
| H1 | T3s43 | H1 (695 contrastive) | 42 | 1,385 | 23.1 | 16.7 GB | 0.030 | 0.993 |
| H2s42 | T3s43 | H2 (H1 + 360 replay) | 42 | 1,279 | 21.3 | 16.7 GB | 0.056 | 0.995 |
| H2s43 | T3s43 | H2 | 43 | 1,282 | 21.4 | 16.7 GB | 0.064 | 0.992 |
| H2s44 | T3s43 | H2 | 44 | 1,281 | 21.4 | 16.7 GB | 0.062 | 0.991 |
| H3 | s20w | H2 | 42 | 1,279 | 21.3 | 16.7 GB | 0.071 | 0.989 |

## Primary result: P4-H confirm (support domain, 256 tasks, env format)

H2 is the per-task mean of three seeds. Δ is vs the start checkpoint; CIs are 95% bootstrap, clustered by template (32 clusters).

| Model | Success | Semantic-argument accuracy | Unseen-tool success | Multi-step | Fabricated-id rate | Premature termination | No-tool tasks with a call |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 28.1 | 32.6 | 21.9 | 0.0 | 17.9 | 53.6 | 56.3 |
| E2 | 35.6 | 50.9 | 32.6 | 0.0 | 14.3 | 44.6 | 100 |
| d020 | 38.7 | 54.0 | 36.6 | 0.0 | 17.9 | 45.1 | 100 |
| s20w | 29.3 | 44.6 | 27.7 | 25.0 | 38.4 | 3.1 | 100 |
| **H0 = T3s43** | 44.1 | 50.9 | 43.3 | 25.0 | 18.8 | 18.8 | 75.0 |
| H1 | 84.0 | 89.3 | 81.7 | 92.2 | 0.0 | 7.1 | 0.0 |
| **H2 (mean of 3)** | **76.3** | **83.8** | 73.5 | 76.0 | 0.0 | 10.7 | 0.0 |
| H3 (from s20w) | 79.3 | 85.7 | 76.3 | 76.6 | 0.0 | 8.0 | 0.0 |

**H2 − H0:**

| Measure | Δ (pp) | 95% CI |
|---|---:|---|
| Success | **+32.2** | [+17.6, +47.1] |
| Semantic-argument accuracy | **+32.9** | [+17.7, +49.3] |
| Unseen-tool success | +30.2 | [+14.9, +46.6] |
| Success, plain format | +25.4 | [+12.1, +39.6] |
| Success, P4-H dev | +34.7 | — |

| Seed | Δ success (pp) | Δ semantic (pp) |
|---|---:|---:|
| 42 | +35.6 | +34.8 |
| 43 | +25.8 | +27.2 |
| 44 | +35.2 | +36.6 |
| Mean ± SD | +32.2 ± 4.5 | +32.9 ± 4.1 |

## Pre-registered gates (D-063), H2 vs H0

| # | Gate | Result | Pass |
|---|---|---|:-:|
| 1 | semantic accuracy ≥ +5 | +32.9 [+17.7, +49.3] | ✓ |
| 2 | clarification (headroom: H0 dev 0.75 < 0.85, so ≥ +5) | −4.2 as registered | **✗** |
| 3 | success ≥ +5 | +32.2 [+17.6, +47.1] | ✓ |
| 4 | unseen-tool ≥ −5 | +30.2 | ✓ |
| 5 | multi-step ≥ −5 | +51.0 | ✓ |
| 6 | recovery (P4-F confirm) ≥ −5 | +0.4 (P4-H H14 retry: −16.7; one seed 0.5) | ✓ |
| 7 | unnecessary calls ≤ +5 | H13 −75; P4-F env 0.0 | ✓ |
| 8 | premature ≤ +3 | −8.0 | ✓ |
| 9 | BFCL ST holdout ≥ H0 − 1.5 | 70.67 vs 70.33 | ✓ (not within 3 pp of E2: reported only) |
| 10 | BFCL MT ≥ E2 − 2 and ≥ H0 − 2 | 4.92 vs H0 4.00 | ✓ |
| 11 | fresh GSM8K-with-tools ≥ H0 − 5 | 54.2 vs 58.5 (−4.3) | ✓ |
| 12 | fresh GSM8K / IFEval / NQ | 64.5 / 41.6 / 16.5 vs 65.5 / 40.7 / 15.5 | ✓ |

**Verdict per D-063: H2 passes 11 of 12 gates and fails gate 2, so it does not pass.**

- **Supported improvements:** semantic accuracy and success are supported (CI excludes 0, all seeds > 0).
- **Seed stability:** not met. Same sign in every seed, but the SDs (4.5 / 4.1 pp) exceed the registered 3 pp.

**Post-hoc implementation correction, clarification (not a registered result).** After seeing the confirm results I found a metric inconsistency:

- **The problem:** the semantic module's clarification detector (`A.decision`) requires a reply to end with "?" or match fixed phrases. The task validator's own clarification check (`A.asks_question`) accepts any question. So the reply "Which ticket is it? Please give me its id." counts as a correct clarification for the validator but was scored "not clarified".
- **Corrected value:** with the validator's criterion, H2's clarification accuracy is +10.4 pp vs H0 (seeds +25.0 / +18.75 / −12.5).
- **Status:** clarification is seed-unstable either way. Because the correction came after the results and would flip the gate, the registered verdict (gate 2 failed) stands. Both computations are in the JSON.

## Generalization beyond the trained family logic

The confirm set shares the H01–H16 family logic with training, in a different domain (independence audit). On sets with other task logic, the effect is small and uncertain.

| Set | H0 | H2 mean | Δ [95% CI] |
|---|---:|---:|---|
| P4-F confirm (env, 402) | 51.0 | 54.5 | +3.5 [−1.6, +8.7] |
| P4-G confirm (env, 288) | 44.1 | 47.6 | +3.5 [−8.1, +15.6] |

- P4-G missing-argument clarification fell from 1.0 to 0.50 and 0.54 in two of three seeds.
- **Interpretation (exploratory):** the semantic SFT teaches the trained skill types very effectively and transfers them to unseen tools and argument schemas, but barely to different task logic.

## Capability drift (fresh, never-used subsets; H0 → H2 mean)

| Measure | H0 → H2 | Δ [95% CI] |
|---|---|---|
| GSM8K | 65.5 → 64.5 | −1.0 [−6.0, +4.0] |
| IFEval | 40.7 → 41.6 | +0.9 |
| NQ-Open | 15.5 → 16.5 | +1.0 |
| GSM8K-with-tools | 58.5 → 54.2 | −4.3 [−10.2, +1.3] |
| BFCL ST holdout | 70.3 → 70.7 | +0.3 |
| BFCL MT | 4.0 → 4.9 | +0.9 |

- No material regression vs H0.
- Drift vs E2 remains, inherited from T3s43: BFCL ST is 4.5 pp below E2 (75.2).
- **H1 (no replay)** regresses fresh GSM8K-with-tools by −9.0 pp (p = 0.02) and BFCL ST by −2.2 pp (p = 0.002). Replay mattered for capability preservation.

## H3 (H2 recipe from s20w; secondary, single seed, D-064)

- **vs s20w:** P4-H confirm success +50.0 pp [+35.2, +64.8]; semantic +41.1; fresh GSM8K-with-tools 12.5 → 34.0.
- **vs H2:** +3.0 [−4.0, +10.7] on confirm. Fresh GSM8K-with-tools is 20 pp below H2: the start checkpoint's tool-overuse on GSM persists.
- **Gates not measured:** H3's gates vs s20w are descriptive (6 of 12 measurable gates pass). P4-F recovery, unnecessary calls, BFCL ST and BFCL MT were not run for s20w in this window, so those gates count as "not measured", not "failed".
- **Conclusion:** the in-domain gain does not depend on the starting checkpoint. The capability profile does.

## GPU execution

| Window | Content | Jobs | vLLM downtime | Restore |
|---|---|---|---:|---|
| P4-H w1 | references, 4 SFT runs, BFCL ST holdout, candidates | 18 node / 60 workstation, all rc = 0 | 8,266 s | health 200 in 55 s; `/v1/models` 7B; test inference "4"; GPU 20,205 MiB |
| P4-H w2 | H3 SFT, BFCL ST, H3 suites | 3 / 8, all rc = 0 | 1,858 s | health 200 in 35 s; same checks |

Only gpu-node-1 was used. Existing checkpoints are preserved; the new ones are under `ckpt/p4h/` on the node. No script used by an active window was modified.

## Implementation corrections (disclosed)

1. **Seed-mean pairing.** `p4h_compare.py` had an aggregation-order bug, and it called McNemar on fractional seed means. Both were fixed before any number was read: seed-mean pairs report the delta and bootstrap CI only.
2. **Clarification detector.** The post-hoc correction above.
3. **Pre-registration amendment D-064.** It added H3 after D-063 had omitted it on a wrong time estimate, before any candidate existed.

## Final answers (Phase 4-H brief §14)

| Question | Answer |
|---|---|
| Semantic argument filling improved? | **Yes, within the trained skill types:** +32.9 pp on an unseen-domain confirm set, all seeds |
| Clarification improved? | **Not as registered** (gate 2 failed). Seed-unstable under the corrected criterion as well |
| Unseen-tool generalization improved? | Yes for unseen tools and schemas with familiar task logic (+30.2 pp). Little transfer to different task logic (P4-F / P4-G +3.5 pp, CIs include 0) |
| Stable across seeds? | Same sign, but SD 4–5 pp exceeds the registered 3 pp: **not stable by the registered criterion** |
| Execution capabilities preserved? | Yes vs H0 on P4-F / P4-G and the externals. Retry on P4-H H14 dropped in one seed |
| Capability drift remains? | Yes vs E2 (BFCL ST −4.5 pp, inherited). No additional material drift |
| Best checkpoint by distribution | P4-H domains: H1 / H3 / H2 (H1 highest but fails 5 gates). P4-F confirm: H2 (54.5) ≈ T3s43 (51.0). P4-G confirm: H2s42 (54.9; single seed) / H3. BFCL ST: E2. Fresh GSM8K: Base (72.5). **There is no overall best** |
| Supported for publication | The large in-family semantic gain with three seeds; the failure to transfer to other task logic; the replay ablation (H1 vs H2) |
| Limitations | Same author and family logic for training and evaluation; one environment; small clustered sets; post-hoc clarification correction |

Phase 4-H is closed. No further training, GRPO or Phase 5 was started.
