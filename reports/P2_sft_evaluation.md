# P2 · SFT evaluation: pre-registered holdout comparison

**Result.** The selected SFT model is **E2**: 5,000 rows, 5% When2Call no-tool data, LoRA, merged weights sha `a682bfe9…`.
- On the frozen BFCL v4 holdout (n = 3,175) it scores **75.4% [73.9, 76.9]**, against **70.0% [68.4, 71.5]** for the base model in the same window.
- Difference **+5.4 pp**, paired 95% CI **[+4.1, +6.6]**; 306 fixed vs 135 broken; McNemar exact **p = 2.4e-16**.
- Against the P1 base-model run (70.3%): +5.1 pp [+3.8, +6.3].

**Where the gain comes from.** Almost all of it is in the **decision not to call**:
- **No-tool:** +15.7 pp (61.1% → 76.8%).
- **Tool-required:** +0.5 pp, not significant (74.2% → 74.7%).
- Argument-value accuracy does not improve, so **one of the five success targets is missed**.

**Integrity notes:**
- The holdout was generated **once**, after model selection, which was made on dev only (D-028, D-029, D-030; all committed before this run).
- The base model's P1 holdout results were seen before Phase 2 (D-024 disclosure).
- No prompt, parser, data, ratio or checkpoint decision used holdout results.

## 1. Main metrics (frozen holdout; official BFCL checker; bootstrap CIs over 10,000 resamples)

| Metric | Base (P1 run) | Base (same window) | **SFT E2** | Δ (E2 − same-window base) |
|---|---|---|---|---|
| **Official BFCL accuracy** | 70.3 [68.7, 71.9] | 70.0 [68.4, 71.5] | **75.4 [73.9, 76.9]** | **+5.4 [+4.1, +6.6]** |
| Macro accuracy (10 categories) | 72.2 | 71.4 | 73.8 | +2.4 |
| Tool-required accuracy (2,146) | 74.4 | 74.2 | 74.7 | +0.5 [−0.9, +1.9], p = 0.55 |
| No-tool accuracy (1,029) | 61.8 | 61.1 | 76.8 | **+15.7 [+13.0, +18.3]**, p = 1.3e-31 |
| Tool-selection accuracy (tool-required) | 93.0 | 92.9 | 92.8 | −0.1 |
| Argument-value accuracy (name-matched calls) | 83.4 | 83.4 | 83.3 | −0.1 |
| Joint tool + argument accuracy | 74.4 | 74.2 | 74.7 | +0.5 |
| Accuracy when both models invoke (tool-required, n = 2,071) | — | 75.9 | 77.2 | +1.4 (116 fixed / 88 broken, p = 0.058) |
| Parallel-call accuracy (396) | 78.3 | 78.0 | 79.0 | +1.0 |
| JSON validity | 99.6 | 99.6 | 99.6 | 0.0 |
| Schema validity (predicted calls) | 92.7 | 92.2 | 95.6 | +3.4 |
| Hallucinated-tool rate (per call) | 2.86 | 3.42 | **0.89** | −2.5 |
| Unnecessary-call rate (no-tool samples) | 38.2 | 38.9 | **23.2** | −15.7 |
| Missing-call rate (tool-required samples) | 1.9 | 2.0 | **3.0** | +1.1 |
| Truncation rate (4,096 tokens) | 0.47 | 0.35 | 0.06 | −0.29 |
| Mean prompt / output tokens | 666 / 78.8 | 666 / 74.5 | 666 / 50.2 | output −33% |
| Batch generation, 3,175 prompts | 166.8 s | 164.8 s | 150.1 s | |
| **Single-stream latency, 50 smoke prompts: mean / p50 / p90** | 0.35 / 0.25 / — s (P1) | 0.352 / 0.250 / 0.646 s | **0.288 / 0.234 / 0.431 s** | shorter outputs |

### Tool invocation as binary classification (positive = at least one call)

| | TP | FN | FP | TN | Precision | Recall | F1 | Invocation rate |
|---|---|---|---|---|---|---|---|---|
| Base (same window) | 2,104 | 42 | 400 | 629 | 0.840 | 0.980 | 0.905 | 78.9% |
| **SFT E2** | 2,081 | 65 | 239 | 790 | **0.897** | 0.970 | **0.932** | 73.1% |

Invocation correctness here is separate from tool selection (92.8% vs 92.9%) and from argument values (83.3% vs 83.4%).

## 2. Per category (paired, same samples)

| Category | n | Base | SFT E2 | Δ pp [95% CI] | Fixed / broken | McNemar p |
|---|---|---|---|---|---|---|
| simple_python | 366 | 89.9 | 91.3 | +1.4 [−1.1, +3.8] | 13 / 8 | 0.38 |
| multiple | 184 | 85.9 | 85.9 | 0.0 [−3.8, +3.8] | 6 / 6 | 1.0 |
| parallel | 183 | 82.5 | 82.5 | 0.0 [−4.4, +4.4] | 9 / 9 | 1.0 |
| parallel_multiple | 183 | 77.0 | 79.8 | +2.7 [−3.3, +8.2] | 17 / 12 | 0.46 |
| live_simple | 237 | 71.3 | 71.3 | 0.0 [−3.8, +3.8] | 10 / 10 | 1.0 |
| live_multiple | 963 | 65.2 | 65.3 | +0.1 [−2.2, +2.4] | 61 / 60 | 1.0 |
| live_parallel | 11 | 63.6 | 54.5 | −9.1 [−27.3, 0.0] | 0 / 1 | 1.0 |
| live_parallel_multiple | 19 | 52.6 | 52.6 | 0.0 [−31.6, +31.6] | 4 / 4 | 1.0 |
| **irrelevance** | 220 | 66.4 | **78.2** | **+11.8 [+6.8, +16.8]** | 31 / 5 | 1.3e-5 |
| **live_irrelevance** | 809 | 59.7 | **76.4** | **+16.7 [+13.7, +19.8]** | 155 / 20 | 4.6e-27 |

## 3. Sensitivity analyses (D-018)

| Subset | n | Base | SFT E2 | Δ pp [95% CI] | p |
|---|---|---|---|---|---|
| All holdout | 3,175 | 70.0 | 75.4 | +5.4 [+4.1, +6.6] | 2.4e-16 |
| Without the 84 schema-invalid-gold samples and the 14 holdout gold answers the official checker rejects | 3,089 | 70.8 | 76.3 | +5.5 [+4.2, +6.8] | 1.5e-16 |
| Only the 84 schema-invalid-gold samples | 84 | 40.5 | 41.7 | +1.2 [−6.0, +8.3] | 1.0 |
| Samples offering a tool whose *family* occurs in the xLAM training pool | 1,067 | 67.9 | 74.0 | +6.2 [+3.8, +8.5] | 6.2e-7 |
| Samples with no xLAM tool-family overlap | 2,108 | 71.1 | 76.0 | +5.0 [+3.5, +6.5] | 1.1e-10 |

The gain survives removing problem labels. It is similar with and without coarse tool-domain overlap, so it is not driven by tool-family familiarity. Exact query, template and schema overlaps were removed from training altogether (`P2_dataset_audit.md`).

## 4. Untouched confirmatory set (D-024; scored once, now)

| Category | n | Base | SFT E2 | Δ [95% CI] | Fixed / broken | p |
|---|---|---|---|---|---|---|
| simple_java | 100 | 26.0 | 29.0 | +3.0 [0.0, +7.0] | 3 / 0 | 0.25 |
| simple_javascript | 50 | 28.0 | 28.0 | 0.0 [−6.0, +6.0] | 1 / 1 | 1.0 |
| live_relevance (must call) | 16 | 93.8 | 93.8 | 0.0 | 0 / 0 | 1.0 |
| **All** | 166 | 33.1 [25.9, 40.4] | 34.9 [27.7, 42.2] | +1.8 [−0.6, +4.8] | 4 / 1 | 0.38 |

The direction is consistent, but the set is too small and too different (Java and JavaScript typing, native prompt without BFCL's language hints) to confirm the effect. **The confirmatory evidence is inconclusive, not negative.**
- The base model's low Java/JS accuracy is mostly a format mismatch: those checkers expect string-encoded Java/JS values, and the native prompt gives no hint about that. Type errors ("expected type String, got bool/dict") are 54 of 74 Java failures and 30 of 36 JavaScript failures for the base model, and 53 of 71 and 25 of 36 for E2.
- live_relevance shows that SFT did not reduce calling where a call is needed (15/16 for both).
- *Fix applied while scoring this set:* the official-scorer bridge now loads BFCL entries exactly as `evaluate_task` does (`include_language_specific_hint=False`). The default loading rewrote Java/JS parameter types and crashed the Java checker. For the Python categories that loading changes only descriptions; re-scoring the E2 and P1 holdout runs with the fix reproduced 3,175/3,175 verdicts and error types.

## 5. Statistical notes

- **Decoding noise.** Two base-model holdout runs (P1 and P2, identical configuration) differ by 0.3 pp: 10 vs 20 flips, p = 0.10 (D-027). The SFT effect is about 17× that.
- **Dev → holdout.**
  - Overall: dev predicted +5.7 pp, holdout gives +5.4 pp; the selection generalized.
  - Execution given invocation: dev suggested +4.5 pp, holdout gives +1.4 pp, so that component was partly dev noise (200 paired samples).
  - Tool-required: dev +3.4 pp, holdout +0.5 pp.
- **Tests and intervals.** All p-values are two-sided exact McNemar on discordant pairs. CIs are percentile bootstraps (10,000 resamples, seed 42): paired over samples for differences, unpaired for accuracies. There is no multiplicity correction across categories; the primary endpoint was a single, pre-specified test.

## 6. Success criteria (brief §10, pre-registered in D-028)

| Target | Result | Met? |
|---|---|---|
| Overall accuracy +3 pp or more | +5.4 pp [+4.1, +6.6] | **Yes** |
| Meaningful reduction in unnecessary calls | 38.9% → 23.2% of no-tool samples (−161 calls; 186 fixed, 25 new) | **Yes** |
| No material regression in tool-required accuracy (≥ −2 pp) | +0.5 pp [−0.9, +1.9] | **Yes** |
| Improved argument-value accuracy | 83.4% → 83.3% | **No** (negative result) |
| JSON validity ≥ 99% | 99.6% | **Yes** |

## 7. What SFT changed

Details are in `P2_failure_transitions.md` §3.
- **Semantic decision: improved, and not only by calling less.**
  - Invocation precision rises 0.840 → 0.897; F1 0.905 → 0.932.
  - 186 of the base model's 400 unnecessary calls are fixed, and only 25 new ones appear.
  - The cost is 23 net additional missed calls (42 → 65).
- **Execution quality: essentially unchanged.**
  - Tool selection and argument values are flat.
  - When both models call, accuracy is +1.4 pp (p = 0.058).
  - Hallucinated tool names fall from 3.4% to 0.9% of calls, and schema validity rises to 95.6%.
  - Wrong argument values are now the dominant failure (365 of 782 E2 failures, 47%).
- **Formatting was never the bottleneck** (JSON validity 99.6% before and after), so none of the gain is formatting.

## Artifacts

- `results/P2_comparison.json`: all of the above.
- `results/P2_failure_transitions.csv`: rows with split = holdout, plus `P2_failure_transitions_holdout.csv`.
- Raw predictions and run metadata: `results/p2_runs/w4/`.
