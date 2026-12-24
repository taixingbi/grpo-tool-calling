# P4-E — Capability drift

All figures come from the final window (w4), with E2 as the reference and the Phase 4 D-045 thresholds:

| benchmark | material regression if |
|---|---|
| GSM8K | ≤ −3 pp and McNemar p < 0.05 |
| IFEval | ≤ −5 pp |
| NQ-Open | ≤ −5 pp |
| BFCL single-turn | ≤ −3 pp |
| BFCL multi-turn | ≤ −2 pp |

The general suite (`data/processed/p3/general_prompts.jsonl`, 700 prompts) contains GSM8K (200), IFEval (150), NQ-Open (200), and GSM8K with tools available (50) and NQ with tools available (100). BFCL single-turn is the 300-prompt dev split. BFCL multi-turn has 800 runs, scored by the safe executor (P3).

Raw numbers are in `results/P4E_comparison.json` under `general`, `bfcl_single_turn_dev`, `bfcl_multi_turn` and `regression_flags`.

## Accuracy (%)

| model | GSM8K | IFEval | NQ-Open | GSM8K + tools | NQ + tools | tool-call rate on GSM8K + tools | BFCL ST dev | BFCL MT |
|---|---|---|---|---|---|---|---|---|
| e2 | 75.5 | 40.7 | 18.0 | 46.0 | 17.0 | 14% | 76.67 | 4.88 |
| s20w | 78.5 | 40.0 | 16.0 | **0.0** | 15.0 | **100%** | 74.33 | **1.12** |
| gs030 | 75.5 | 42.0 | 15.5 | **0.0** | 15.0 | **100%** | 74.33 | **0.75** |
| gs010 | 79.0 | 40.0 | 16.0 | **0.0** | 15.0 | **100%** | 74.67 | **1.12** |
| ge010 | 74.5 | 38.7 | 18.0 | 34.0 | 17.0 | 38% | 75.33 | 5.00 |
| *cross-window references* | | | | | | | | |
| base | 81.5 | 43.3 | 16.0 | 54.0 | 17.0 | 12% | 71.33 | 3.62 |
| s20 | 74.0 | 38.7 | 15.5 | 0.0 | 18.0 | 100% | 59.00 | — |
| d020 | 76.0 | 40.7 | 18.0 | 42.0 | 16.0 | 26% | 74.33 | 5.37 |
| e | 73.5 | 40.7 | 16.0 | 0.0 | 11.0 | 100% | 52.33 | 0.63 |
| f030 | 74.0 | 42.7 | 16.0 | 0.0 | 15.0 | 100% | 53.33 | 0.88 |

## Regression flags vs E2 (D-045)

| model | GSM8K | IFEval | NQ | BFCL ST | BFCL MT | material? |
|---|---|---|---|---|---|---|
| s20w | +3.0 (p 0.36) | −0.7 | −2.0 | −2.33 (p 0.30) | **−3.75 (p 5e-6)** | **yes (MT)** |
| gs030 | 0.0 | +1.3 | −2.5 | −2.33 (p 0.26) | **−4.12 (p 2e-7)** | **yes (MT)** |
| gs010 | +3.5 | −0.7 | −2.0 | −2.00 | **−3.75** | **yes (MT)** |
| ge010 | −1.0 | −2.0 | 0.0 | −1.33 | +0.12 | no |
| gs030 vs s20w (GRPO only) | −3.0 (p 0.11) | +2.0 | −0.5 | 0.0 | −0.38 | no |

GSM8K + tools is not one of the D-045 benchmarks, so it does not enter these flags. It is reported here because it falls by 46 pp (p < 1e-6) for all three balanced models.

## What drifts, and why

1. **Plain capability is preserved.**
   - GSM8K, IFEval and NQ-Open are all within ±3.5 pp of E2 and not significant.
   - The original Execution SFT (E) lost 24 pp of BFCL single-turn. The selected balanced model loses 2.3 pp, inside the −3 pp gate. The When2Call no-tool replay (D-053) is what recovers it: round-1 mixtures without replay lost 17.7–21.3 pp.
2. **Over-calling persists wherever tools are offered outside the environment.**
   - With tools available, every balanced model calls a tool on 100% of GSM8K prompts, for example `search_email` with query "rides" on a word problem. The single-turn answer is then never produced, so accuracy goes from 46% to 0%.
   - On BFCL multi-turn, 546 of 800 s20w runs (610 for gs030) are force-terminated because the model never stops calling. E2 has 19 such runs. Multi-turn accuracy falls from 4.9% to 0.75–1.1%.
   - This is the same failure as the original E (0.63%) and F (0.88%), at a smaller magnitude in the environment but not outside it.
3. **GRPO causes no additional measurable drift** (gs030 vs s20w: every flag clear). The fallback GRPO from E2 (ge010) has no material regression, but it also has no confirmatory gain beyond +2.5 pp.
4. **Interpretation.**
   - Environment no-tool demonstrations (direct answers and "unsupported" replies in the P3 system-prompt format) teach the model when not to call *inside that format*: unnecessary calls are 33–38% on the environment no-tool slices, against 83–88% for E.
   - They do not transfer to the general suite's tool-augmented GSM8K format or to BFCL multi-turn.
   - The fix needs no-tool and stop-calling supervision in those formats too: tool-available math, and multi-turn episodes that end after the task is done. It was not attempted in P4-E.

## Limitations

- One seed. The tool-augmented general prompts are small (50 GSM8K, 100 NQ).
- Env-only reference rows (base, s20, d020, e, f030) come from earlier windows. E2's same-model values match across windows (BFCL ST 76.67 in both; GSM8K 74.5 then 75.5).
- BFCL multi-turn is scored by the project's safe executor, which is equivalent to the official one (P3). Absolute accuracy is low for every model at 1.5B.
