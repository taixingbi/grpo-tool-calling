# P4-E — Balanced Execution SFT (P4E-B)

**Scope.**
- All decisions use dev only: 192 environment tasks, 300 BFCL single-turn dev prompts and 200 GSM8K items.
- Original Phase 4 holdouts were not used.
- The P4-E confirmatory set (`data/processed/p4e/confirm_tasks.jsonl`) was frozen before training and is used only in the final window.
- References are the Phase 4 window-6 runs of E2 and E (the original Execution SFT).
- Gates and the winner rule were pre-registered in D-052 (round 1) and D-053 (round 2) before any result of that round was seen.

## Setup

- **Start checkpoint:** E2 (merged). Training used LoRA r16 with the `configs/p4e_execsft.yaml` settings of the original Execution SFT.
- **Masking:** supervised on all assistant turns (call JSON and final answers). Tool outputs are masked.
- **Data:** environment-verified demonstrations from P3 *train* tasks only. Construction and audits are in `reports/P4E_dataset_balance.md`.

| run | data | steps | wall | s/step | peak reserved |
|---|---|---|---|---|---|
| S10 | mix10 (570 train) | 40 | 712 s | 17.8 | 12.25 GB |
| S20 | mix20 (570) | 40 | 703 s | 17.6 | 12.23 GB |
| S30 | mix30 (570) | 40 | 695 s | 17.4 | 12.23 GB |
| S20r | mix20 + 380 Phase 2 rows sampled like E2's own mixture (359 xLAM / 21 When2Call) | 60 | 717 s | 12.0 | 12.27 GB |
| S20w | mix20 + 266 xLAM + 114 When2Call no-tool rows | 60 | 715 s | 11.9 | 12.25 GB |

- Every run passed the save/reload check: adapter tensor diff 0, argmax agreement ≥ 0.99.
- Replay rows come from the Phase 2 *training* splits only (`scripts/p4e_build_replay.py`, manifest `data/manifests/derived/p4e_replay.json`). No BFCL data was used.

## Results (dev)

| model | success | unnecessary calls | incorrect refusals | semantic args | invented optionals | multi-step | recovery | max-turn stops | BFCL ST | GSM8K | tools_gsm call rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 (start) | 51.0% | 16.7% | 35.1% | 90.1% | 19.8% | 0% | 0% | 0 | 76.67% | 74.5% | 16% |
| E (original Exec SFT) | 44.8% | 83.3% | 0% | 88.7% | 16.4% | 0% | 7.7% | 40 | 52.33% | 73.5% | 100% |
| s10 | 57.8% | 33.3% | 0% | 90.0%¹ | 11.8% | — | 34.8% | — | 55.33% | 73.0% | 100% |
| s20 | 60.4% | 33.3% | 0% | 100% | 14.0% | 37.5% | 32.1% | 23 | 59.00% | 74.0% | 100% |
| s30 | 56.3% | 62.5% | 0% | — | 8.6% | — | — | — | 59.00% | 77.0% | 100% |
| s20r | **61.5%** | 25.0% | 4.8% | 99.0% | 7.7% | **47.5%** | 31.0% | 23 | 66.00% | 77.0% | 100% |
| **s20w (selected)** | 57.3% | 33.3% | 2.4% | 96.7% | 8.3% | 30.0% | 25.7% | 28 | **74.33%** | 77.0% | 100% |

¹ B-category success, not the semantic-argument metric. Cells marked "—" were not extracted for this table. Every value is in `results/p4e_runs/w1/selection.json` or `results/p4e_runs/w2/selection.json`.

**Target families on dev** (C1 search→get, C2 retrieve→calculate, G1 transient retry, G6 timeout retry; out of 8 each):

| model | C1 | C2 | G1 | G6 |
|---|---|---|---|---|
| E2 | 0 | 0 | 0 | 0 |
| E | 0 | 0 | 0 | 2 |
| s20 | 6 | 0 | 1 | 8 |
| s20r | 7 | 3 | 1 | 8 |
| s20w | 2 | 1 | 1 | 8 |

**Category success:**

| model | A single | B semantic | C multi | D disambig. | E no-tool | F clarif. | G recovery | H efficiency |
|---|---|---|---|---|---|---|---|---|
| E2 | 87.5 | 57.5 | 0 | 43.8 | 75.0 | 91.7 | 35.0 | 37.5 |
| E | 62.5 | 87.5 | 0 | 43.8 | 6.3 | 66.7 | 25.0 | 43.8 |
| s20 | 68.8 | 72.5 | 25.0 | 43.8 | 37.5 | 70.8 | 62.5 | 93.8 |
| s20r | 75.0 | 77.5 | 41.7 | 0 | 56.3 | 70.8 | 62.5 | 87.5 |
| s20w | 68.8 | 80.0 | 12.5 | 0 | 43.8 | 100 | 62.5 | 50.0 |

## Gates (D-052)

The gates are:
1. unnecessary calls ≤ 40%;
2. BFCL single-turn ≥ E2 − 3 pp;
3. no material GSM8K regression (−3 pp with p < 0.05).

| model | gate 1 | gate 2: BFCL ST vs E2 (fixed/broken, McNemar p) | gate 3: GSM8K vs E2 | pass |
|---|---|---|---|---|
| s10 | ✓ 33% | ✗ −21.3 pp (6/70, 6e-15) | ✓ | no |
| s20 | ✓ 33% | ✗ −17.7 pp (6/59, 5e-12) | ✓ | no |
| s30 | ✗ 63% | ✗ −17.7 pp | ✓ | no |
| s20r | ✓ 25% | ✗ −10.7 pp (7/39, 2e-6) | ✓ +2.5 pp | no |
| s20w | ✓ 33% | ✓ −2.3 pp (13/20, 0.30) | ✓ +2.5 pp (16/11, 0.44) | **yes** |

**Selected checkpoint: s20w.** It is the only mixture that passes all three gates.

Dev task success against the references (192 tasks; cluster bootstrap CI over the 24 families):

| comparison | Δ | McNemar p | cluster 95% CI |
|---|---|---|---|
| s20w vs E2 | +6.3 pp | 0.18 | [−13.5, +26.6] |
| s20w vs E | +12.5 pp | 0.005 | [−6.8, +31.8] |
| s20r vs E2 | +10.4 pp | 0.024 | [−10.4, +31.3] |
| s20 vs E2 | +9.4 pp | 0.036 | [−9.9, +29.7] |

The family-clustered intervals all include zero. With only 24 families, dev cannot distinguish these models at the family level.

## Findings

1. **Over-calling in the original E came from the data, and rebalancing fixes it inside the environment.**
   - E opened 91.7% of its rows with a call and trained on stub final answers.
   - The balanced mixtures cut dev unnecessary calls from 83% to 25–33% at no-tool shares of 10–20%.
   - At a 30% share the rate is *higher* (63%). The no-tool rows at that share are dominated by templated arithmetic and fact answers, which do not teach when to skip a tool.
2. **Multi-step and recovery appear.** Every balanced run solves G6 8/8, against 0/8 for E2. C1 reaches 6–7/8 in s20 and s20r. Multi-step completion rises from 0% to 30–48%, and incorrect refusals fall from 35% to 0–5%.
3. **Environment-format no-tool demonstrations do not transfer to BFCL.**
   - Round 1 loses 18–21 pp on BFCL single-turn, almost all of it as irrelevance errors (72 against E2's 23).
   - Replaying Phase 2 data recovers it in proportion to the share of When2Call no-tool rows: 5% gives −10.7 pp, 30% gives −2.3 pp.
4. **Trade-off.** The When2Call-heavy replay that restores BFCL also weakens the multi-step gain: C1 falls from 7/8 to 2/8 and C-category success from 42% to 12.5%.
5. **Remaining biases.**
   - Every balanced model calls a tool on 100% of tools-available GSM8K prompts (E2: 16%), although final GSM8K accuracy is unchanged (+2.5 pp, n.s.).
   - D-category disambiguation success falls from 44% to 0% for s10, s20r and s20w: they call tools instead of asking which entity is meant.
   - 23–28 dev episodes hit the max-turn limit, against 0 for E2. They concentrate in G5 permanent failure (keeps retrying a tool that cannot succeed), D1/D2 source choice and C2/C3. For s20w that is 7 G5, 12 D1/D2 and 5 C2/C3 episodes.

## Limitations

- One seed per mixture and dev-only selection. The confirmatory evaluation is in `reports/P4E_final_comparison.md`.
- The step counts differ: 40 steps in round 1 against 60 in round 2, because round 2 has a larger training set at the same epoch count. Round 2 is therefore not a pure ablation of the replay data.
- No-tool shares were tried at 10, 20 and 30% only. The round-2 replay share was set to two levels, pre-registered in D-053.
