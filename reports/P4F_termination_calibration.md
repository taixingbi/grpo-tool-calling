# Phase 4-F — Termination calibration (when to stop calling and answer)

The metrics come from `scripts/p4f_metrics.py`:

- **Correct termination:** the model answers after the first sufficient evidence, on required-tool tasks.
- **Premature:** the model answers before having sufficient evidence.
- **Force termination:** the step limit is hit.
- **Repeat after success:** an identical call follows a successful response.
- **BFCL MT:** official-scorer accuracy, the force-quit rate at 20 steps per turn, and identical repeats per run.

## Env confirm (402 tasks; correct and premature n = 318 required-tool tasks)

| Model | Correct term. env / plain | Premature env / plain | Force env / plain | Repeat-after-success env / plain | Calls/episode env |
|---|---|---|---|---|---:|
| E2 | 42.1 / 56.9 | 52.8 / 37.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.74 |
| s20w | 65.4 / 59.1 | 12.3 / 9.8 | 10.2 / 17.7 | 52.8 / 48.0 | 1.87 |
| gs030 | 67.3 / 54.4 | 7.2 / 7.9 | 13.9 / 23.4 | 52.7 / 52.4 | 2.18 |
| T3 | 60.4 / 55.4 | 22.0 / 23.3 | 7.2 / 9.2 | 17.1 / 24.1 | 1.80 |
| **T3s43** | 59.8 / 56.0 | **26.4 / 25.2** | **4.5 / 7.2** | **3.1 / 30.2** | 1.58 |

## BFCL Multi-Turn (dev = even scenarios, confirm = odd scenarios; 400 entries each)

| Model | Dev acc | Dev force-quit | Confirm acc [95% CI] | Confirm force-quit | Confirm identical repeats/run | Confirm generations/turn |
|---|---:|---:|---|---:|---:|---:|
| base | — | — | 2.75 | 0.25 | 0.06 | 1.84 |
| d020 | — | — | 3.75 | 2.0 | 0.55 | 2.13 |
| E2 | 6.50 | 2.25 | 3.50 | 1.25 | 0.51 | 2.09 |
| s20w | 0.75 | 73.75 | 1.25 | 76.0 | 11.71 | 9.99 |
| gs030 | 0.50 | 79.25 | 1.00 | 81.0 | 12.45 | 11.60 |
| T3 | 2.50 | 40.0 | 3.75 | 40.25 | 5.39 | 4.98 |
| **T3s43** | 3.25 | 21.75 | **4.50** | **18.0** | 2.35 | 3.17 |

Paired, s20w → T3s43, confirm: +3.25 pp [+0.75, +6.25], p = 0.002.

## Findings

1. **The repeat loop is largely broken.** In BFCL MT, T3s43 cuts force-quits from 76% to 18% and identical repeats from 11.7 to 2.4 per run. It's the first trained checkpoint to exceed E2 on MT accuracy (4.50 vs 3.50, not significant). In the env tasks, repeat-after-success falls from 52.8% to 3.1% (env format). This is the targeted root cause from `P4F_root_cause_analysis.md`: s20w had no post-response supervision in the plain/BFCL format, and in the env format it was trained to repeat after errors.
2. **It overshoots into premature termination.** Premature termination on env confirm doubles, 12.3 → 26.4%, and multi-step completion falls 32.8 → 19.7. The model now stops after the first successful response even when the task needs a second step (X2: convert, then create). The correction moved the stop boundary instead of making it state-dependent.
3. **Seed dependence.** On identical data, T3 and T3s43 differ by:
   - 22 pp in MT force-quit;
   - 14 pp in env repeat-after-success.

   Termination behaviour after 60 steps is not stable across seeds, so a single-seed termination result shouldn't be trusted.
4. **The plain format is only partly corrected.** Repeat-after-success in the plain format is still 30.2% for T3s43, vs 3.1% in the env format.
5. **Absolute BFCL MT accuracy is very low** for every model (< 5%) at 1.5B. The termination fix removes a failure mode, but doesn't produce multi-turn competence.
