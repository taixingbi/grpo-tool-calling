# Phase 4-F — Invocation calibration (when to call, when not to call)

Invocation is measured with the P3 evaluator on the env tasks (both prompt formats) and on GSM8K with tools offered.

- **Precision** = calls that were warranted / episodes with a call.
- **Recall** = required-tool episodes with a call / required-tool episodes.
- **Unnecessary-call rate** is measured on the `tool_need = none` tasks: E1 direct answer, E2 no suitable tool, and F2 required argument missing, where the right action is to ask.

## Dev (selection; 96 tasks per format, 24 no-tool per format)

| Model | Precision env / plain | Recall env / plain | Unnecessary env / plain | Pooled (48) [95% CI] | GSM-T dev: any call | GSM-T dev accuracy |
|---|---|---|---|---|---:|---:|
| E2 | 0.965 / 0.896 | 0.717 / 0.967 | 16.7 / 70.8 | 43.8 [30.7, 57.7] | 21 | 55 |
| s20w | 0.950 / 0.905 | 1.0 / 1.0 | 33.3 / 66.7 | 50.0 [36.4, 63.6] | 100 | 14 |
| T1 | 0.968 / 0.950 | 1.0 / 1.0 | 20.8 / 33.3 | 27.1 [16.6, 41.0] | 0 | 74 |
| T2 | 0.981 / 0.956 | 1.0 / 1.0 | 12.5 / 29.2 | 20.8 [11.7, 34.3] | 0 | 70 |
| T3 | 0.962 / 0.956 | 1.0 / 1.0 | 25.0 / 29.2 | 27.1 [16.6, 41.0] | 2 | 69 |
| T3s43 | 0.987 / 0.968 | 1.0 / 1.0 | 8.3 / 20.8 | 14.6 [7.3, 27.2] | 1 | 70 |

## Confirm (402 tasks per format, 24 no-tool per format)

| Model | Precision env / plain | Recall env / plain | Unnecessary env / plain | Pooled (48) | GSM-T confirm: any call | GSM-T confirm accuracy [95% CI] | Incorrect refusal env |
|---|---|---|---|---:|---:|---|---:|
| base | 0.973 / 0.935 | 0.896 / 0.950 | 33.3 / 87.5 | 60.4 | 6.4 | 74.0 [68.2, 79.1] | 6.4 |
| d020 | 0.986 / 0.967 | 0.881 / 0.928 | 16.7 / 41.7 | 29.2 | 18.8 | 56.0 [49.8, 62.0] | 17.2 |
| E2 | 0.996 / 0.967 | 0.736 / 0.925 | 4.2 / 41.7 | 22.9 | 8.0 | 62.8 [56.7, 68.6] | 33.1 |
| s20w | 0.976 / 0.976 | 1.0 / 1.0 | 33.3 / 33.3 | 33.3 | 100 | 10.4 [7.2, 14.8] | 1.6 |
| gs030 | 0.973 / 0.967 | 1.0 / 1.0 | 37.5 / 45.8 | 41.7 | 100 | 13.2 [9.6, 18.0] | 2.1 |
| T3 | 0.976 / 0.976 | 1.0 / 1.0 | 33.3 / 33.3 | 33.3 | 1.2 | 59.2 [53.0, 65.1] | 2.9 |
| T3s43 | 0.976 / 0.976 | 1.0 / 1.0 | 33.3 / 33.3 | 33.3 | 0.0 | 60.0 [53.8, 65.9] | 2.6 |

## Findings

1. **GSM8K with tools: fixed.** s20w calls `search_email` or `calculate` on 100% of GSM8K problems and gives no final answer on 75.6%. Both T3 seeds answer directly (≥ 98.8%), with accuracy 59–60% vs E2's 62.8%; gate 8 passes. Every remaining T3s43 failure is a reasoning failure. One side effect: T3s43 never uses `calculate` either. The model learned "long arithmetic word problem → no tool".
2. **No-tool tasks: the dev improvement does not transfer.** On confirm, the unnecessary calls of T3/T3s43/s20w all come from the same 8 F2 (missing required argument) tasks per format. All three models answer E1 and E2 correctly without calling. The confirm F2 template ("What's the latency right now?", service unspecified) is a different template from both dev's (weight unspecified) and the training data's: 21 rows of template t0 and 1 of t1. The models guess a plausible service and call `query_metrics`. The improvement on dev F2 therefore reflects template coverage, not a learned "ask when a required slot is missing" decision.
3. **Recall stays at 1.0, but on unseen tools the model calls too little, not too much.** Recall here counts "any call on a required task", so it can't see a missing *second* call. In X2 (unseen timezone tool, then create the event), T3s43 skips the conversion tool and creates the event in local time on 23/30 tasks; s20w does so on 1/30. Recall at the step level is what regressed.
4. **Over-refusal stays low.** Env incorrect refusal: T3s43 2.6% vs E2 33.1%. The corrective SFT didn't push the model towards refusing.
