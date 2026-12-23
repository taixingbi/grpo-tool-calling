# P2 · Failure-transition analysis

**Question.** Does SFT improve semantic tool-calling decisions, or does it only change how often the model calls a tool?

**Method:**
- Every SFT model is compared with the base model (E0) on **identical samples**: the 300-sample dev split for the pilots, and the frozen holdout for the final comparison (§3).
- Verdicts come from the official BFCL checker.
- Error types come from the P1 custom scorer, which agrees with the official checker 100% on real predictions. They are grouped as in brief §8.
- Source code: `scripts/p2_evaluate.py`; counts: `results/P2_failure_transitions.csv`.

Each comparison is split two ways:
1. **Decision:** was the invoke / don't-invoke decision right, before and after?
2. **Execution given invocation:** on tool-required samples where **both** models made a call, did correctness change? This isolates tool selection and argument quality from any shift in the tendency to call.

## 1. Pilot transitions on dev (reference: E0, same window)

### Overall

| | C→C | I→C (fixed) | C→I (broken) | I→I | Net |
|---|---|---|---|---|---|
| E1 (0% no-tool) | 156 | 16 | 57 | 71 | −41 |
| **E2 (5%)** | 201 | **29** | **12** | 58 | **+17** |
| E3 (10%) | 197 | 34 | 16 | 53 | +18 |
| E4 (20%) | 189 | 32 | 24 | 55 | +8 |

### By base-model error type

"Ref errors" are E0's errors of that type. Fixed / same / other is what became of them. New and introduced count the SFT model's errors of that type, and how many of those were correct in E0.

| Error group | E0 errors | E1 fixed / same / other · new (introduced) | E2 | E3 | E4 |
|---|---|---|---|---|---|
| Unnecessary tool call | 33 | 0 / 33 / 0 · 80 (47) | **12 / 21 / 0 · 23 (2)** | 21 / 12 / 0 · 12 (0) | 21 / 12 / 0 · 12 (0) |
| Missing tool call | 1 | 0 / 0 / 1 · 0 (0) | 0 / 1 / 0 · 4 (2) | 0 / 1 / 0 · 7 (5) | 0 / 1 / 0 · **18 (12)** |
| Wrong tool selection (incl. hallucinated tool) | 5 | 1 / 4 / 0 · 6 (0) | 1 / 4 / 0 · 6 (0) | 0 / 4 / 1 · 6 (0) | 1 / 4 / 0 · 5 (1) |
| Wrong argument value (incl. type, missing required) | 41 | 13 / 27 / 1 · 38 (10) | **14 / 25 / 2 · 33 (8)** | 11 / 27 / 3 · 38 (10) | 8 / 29 / 4 · 40 (11) |
| Parallel-call error (wrong count) | 6 | 2 / 3 / 1 · 4 (0) | 2 / 3 / 1 · 4 (0) | 2 / 3 / 1 · 6 (1) | 2 / 3 / 1 · 4 (0) |
| Formatting / truncation | 1 | 0 / 0 / 1 · 0 (0) | 0 / 0 / 1 · 0 (0) | 0 / 0 / 1 · 0 (0) | 0 / 0 / 1 · 0 (0) |

### Decision vs execution

| | No-tool decisions W→R / R→W | Tool-required decisions R→W / W→R | Both invoked (tool-required): n | Accuracy E0 → SFT | Fixed / broken | McNemar p |
|---|---|---|---|---|---|---|
| E1 | 0 / 47 | 0 / 2 | 203 | 74.4 → 77.3 | 16 / 10 | 0.33 |
| **E2** | 12 / 2 | 3 / 1 | 200 | **74.5 → 79.0** | **17 / 8** | 0.11 |
| E3 | 21 / 0 | 6 / 1 | 197 | 74.1 → 75.1 | 13 / 11 | 0.84 |
| E4 | 21 / 0 | 16 / 0 | 187 | 74.3 → 73.8 | 11 / 12 | 1.00 |

## 2. Interpretation (pilot)

1. **E1 changes tendency only, and in the wrong direction.** It fixes none of E0's 33 unnecessary calls and adds 47 more. Its +2.9 pp execution gain (77.3 vs 74.4 when both invoke) is real but small and not significant.
2. **E3 and E4 also change tendency only, in the other direction.**
   - Their entire gain over E0 comes from the invocation decision: 21 no-tool decisions fixed, none broken.
   - That is paid for with tool-required decisions turned into non-calls (6 for E3, 16 for E4), mostly requests for optional parameters (see `P2_data_ablation.md` finding 3).
   - Given invocation, they are no better than the base model (E3 +1.0 pp, p = 0.84; E4 −0.5 pp).
3. **E2 improves both.**
   - The decision: 12 no-tool fixes against 2 breaks; 3 needed calls lost and 1 gained.
   - Execution: +4.5 pp on samples where both models call (17 fixed, 8 broken).
   - Argument-value errors fall 41 → 33, tool-selection errors are unchanged, and hallucinated tools drop from 1.9% to 0.3% of calls.

   On 200 paired samples the execution gain alone is not significant (p = 0.11). The holdout comparison (§3) has about 15× the power.
4. **The semantic-vs-tendency answer, on the pilot evidence.** At high ratios, no-tool data mainly moves the model's invocation threshold. At 5% the model gets more selective *and* executes better when it calls. Formatting played no part: JSON validity was already 99.7%, and formatting errors are 0–1 in every model.

## 3. Final comparison on the frozen holdout (E2 vs the same-window base model; n = 3,175)

### Overall

| C→C | I→C (fixed) | C→I (broken) | I→I | Net | McNemar exact p |
|---|---|---|---|---|---|
| 2,087 | **306** | **135** | 647 | **+171 (+5.4 pp)** | 2.4e-16 |

### By base-model error type

| Error group | Base errors | Fixed | Same type | Other type | E2 errors (introduced, base correct) | Net change |
|---|---|---|---|---|---|---|
| Unnecessary tool call | 400 | **186** | 214 | 0 | 239 (25) | **−161** |
| Missing tool call | 36 | 4 | 28 | 4 | 60 (22) | **+24** |
| Wrong tool selection (incl. hallucinated) | 60 | 18 | 34 | 8 | 44 (6) | −16 |
| Wrong argument value (incl. type, missing required) | 400 | 84 | 293 | 23 | 388 (78) | −12 |
| Parallel-call error | 49 | 14 | 31 | 4 | 45 (4) | −4 |
| Formatting / truncation | 8 | 0 | 4 | 4 | 6 (0) | −2 |

### Decision vs execution

| | Right → right | Wrong → right | Right → wrong | Wrong → wrong |
|---|---|---|---|---|
| No-tool decision (1,029) | 604 | **186** | 25 | 214 |
| Tool-required decision (2,146) | 2,071 | 10 | **33** | 32 |

**Execution given invocation** (tool-required samples where both models call, n = 2,071): 75.9% → 77.2%, +1.4 pp (116 fixed, 88 broken, p = 0.058).

### What the newly skipped calls are

These are the 33 tool-required samples where the base model called and E2 did not; 32 contain text.
- **25 are clarification questions**, mostly about parameters that have defaults or can be inferred: "could you please specify the type of dish and the maximum cooking time", "the cinema hall you're interested in", "the size of the deck".
- **7 are refusals.**

When2Call's clarification type is applied where BFCL expects a call, even at 5% no-tool data (half of it clarification).

## 4. Conclusion: semantic decision or tendency?

1. **The decision improves for real.**
   - If SFT only lowered the urge to call, fixed unnecessary calls would be matched by broken needed calls. On the holdout, **186 unnecessary calls are fixed while 33 needed calls are lost** (10 gained).
   - Invocation precision rises 0.840 → 0.897 while recall moves only 0.980 → 0.970; F1 rises 0.905 → 0.932.
   - E2 tells "no suitable tool" apart from "call" better, rather than calling uniformly less: its invocation rate falls 5.8 pp, but no-tool accuracy rises 15.7 pp.
2. **Execution barely improves.**
   - Argument-value errors fall only from 400 to 388 (84 fixed, 78 introduced: essentially churn). Tool-selection errors fall from 60 to 44.
   - Hallucinated tool names drop sharply (3.4% → 0.9% of calls).
   - Given invocation, accuracy gains a marginal +1.4 pp.
   - **SFT on xLAM did not teach better argument values for BFCL**, and wrong values are now 47% of E2's failures.
3. **The pilot overstated execution gains** (dev +4.5 pp on 200 pairs vs holdout +1.4 pp on 2,071). Decision gains reproduced: dev no-tool +10.5 pp vs holdout +15.7 pp.
4. **Formatting played no part**: JSON validity 99.6% → 99.6%; formatting and truncation errors 8 → 6.
5. **Implications for Phase 3/4.**
   - The remaining semantic errors are argument values (365 primary errors) and the clarification side effect (≈25 calls lost).
   - Both suit execution-grounded rewards. A wrong value yields a wrong tool result; a clarification where a default exists yields no result.
   - They do not suit more xLAM-style SFT data, which did not help from 5k to 20k rows.
