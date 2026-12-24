# Phase 4-F — Capability drift

The data comes from the w2 confirmatory window, where every model was evaluated in the same window. Thresholds are D-045's:

- GSM8K: −3 pp with p < 0.05;
- IFEval: −5 pp;
- NQ-Open: −5 pp;
- BFCL ST: −3 pp;
- BFCL MT: −2 pp.

## General suite and BFCL (%)

| Model | GSM8K (200) | IFEval (150) | NQ-Open (200) | tools_gsm (50) | tools_gsm call rate | tools_nq (100) | BFCL ST holdout (3,175) | BFCL MT odd (400) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 83.0 | 42.7 | 15.5 | 60 | 6 | 17 | 70.05 | 2.75 |
| d020 | 75.0 | 40.7 | 17.5 | 40 | 18 | 15 | 74.14 | 3.75 |
| E2 | 75.0 | 39.3 | 17.5 | 44 | 14 | 17 | 75.21 | 3.50 |
| s20w | 78.5 | 39.3 | 16.0 | 0 | 100 | 15 | 72.44 | 1.25 |
| gs030 | 78.0 | 38.0 | 17.0 | 0 | 100 | 15 | 73.42 | 1.00 |
| T3 | 76.0 | 40.7 | 14.5 | 44 | 2 | 15 | 68.72 | 3.75 |
| T3s43 | 70.0 | 40.0 | 15.0 | 46 | 0 | 15 | 70.20 | 4.50 |

## Material flags (D-045)

| Pair | GSM8K | IFEval | NQ | BFCL ST | BFCL MT |
|---|---|---|---|---|---|
| s20w → T3s43 | **−8.5, p = 0.024 (material)** | +0.7 | −1.0 | −2.24 | +3.25 |
| s20w → T3 | −2.5, p = 0.52 | +1.3 | −1.5 | **−3.72 (material)** | +2.5 |
| E2 → T3s43 | −5.0, p = 0.18 | +0.7 | −2.5 | **−5.01 (material)** | +1.0 |
| E2 → T3 | +1.0 | | | **−6.49 (material)** | +0.25 |
| E2 → s20w | +3.5 | 0.0 | −1.5 | −2.77 | **−2.25, p = 0.049 (material)** |

## Reading

- **GSM8K without tools.** The GSM8K drop is seed-dependent. T3s43 regresses materially, while T3 does not; T3 → T3s43 is −6.0 pp, p = 0.029. The two seeds had identical data, so this is optimisation noise at this budget, not a property of the mixture. Neither seed exceeds s20w.
- **BFCL ST.** It moves further from E2 for both seeds, by −5.0 and −6.5 pp. The corrective data includes plain-format rows with xLAM-train distractor tools. These rows teach "don't call unless needed" and likely suppress some necessary BFCL ST calls.
- **IFEval and NQ-Open.** They are unchanged within noise for every model.
- **GSM8K with tools offered.** The inappropriate invocation is fixed: tools_gsm goes from 0 to 46%. On the executed GSM-T confirm suite (250 items) T3s43 makes **no** tool call at all, so every remaining failure is a reasoning failure (100 of 100). For s20w, 191 of 224 failures were inappropriate invocation (no final answer after looping on tools).
