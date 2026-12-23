# P2 · Pilot data-composition ablation (E0–E4)

**Question.** How much no-tool data should the SFT mixture contain?

**Setup:**
- 5,000-row mixtures, 312 optimizer steps each (one pass over 4,992 rows), identical everything else.
- Evaluated on the **frozen 300-sample dev split only**.
- Selection follows the rule pre-registered in DECISIONS **D-028**. It was committed in `a8f3fb9` at 20:41 EST, before any pilot result existed. E1's first dev score was available at 20:58.

**Result: E2 (5% When2Call) is selected.**
- It is the only mixture that improves both tool-required (+3.4 pp) and no-tool (+10.5 pp) accuracy over the base model.
- Dev accuracy: 76.7% vs 71.0% (+5.7 pp, paired 95% CI [+1.7, +9.7], McNemar exact p = 0.012).

## Design

| | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| Model | base | LoRA SFT | LoRA SFT | LoRA SFT | LoRA SFT |
| xLAM rows | — | 5,000 | 4,750 | 4,500 | 4,000 |
| When2Call no-tool rows | — | 0 | 250 (5%) | 500 (10%) | 1,000 (20%) |
| No-tool composition (no-suitable / clarification) | — | — | 121 / 129 | 237 / 263 | 502 / 498 |
| Total / supervised tokens | — | 2.72 M / 270 k | 2.69 M / 264 k | 2.67 M / 258 k | 2.62 M / 244 k |
| Train time (312 steps + 3 evals) | — | 1,078 s | 1,074 s | 1,075 s | 1,057 s |
| Peak GPU memory, torch allocated / reserved | — | 7.5 / 13.6 GB | 7.5 / 13.6 GB | 7.5 / 18.5 GB | 7.5 / 16.2 GB |
| Mean training loss | — | 0.038 | 0.057 | 0.073 | 0.105 |

**Held identical:**
- base model `Qwen/Qwen2.5-1.5B-Instruct@989aa79`;
- LoRA r16 / α32 / 0.05 on all linear layers;
- lr 1e-4 with cosine schedule and 3% warmup;
- effective batch 16, 312 steps, seed 42;
- native template, assistant-only loss;
- decoding: greedy, vLLM 0.17.1, D-014.

**Sampling is nested** (D-025): E4's xLAM rows ⊂ E3's ⊂ E2's ⊂ E1's.

**Remaining compute differences:**
- Total tokens fall by 3.6% from E1 to E4, and supervised tokens by 10%, because no-tool replies are short.
- Wall time is within 3%.

**Reference.** All paired statistics are against the E0 rerun in the same window (D-027). P2 reruns of E0 and E2 in a later window reproduced every verdict (0/300 flips), though only 90–96% of completions were text-identical. Against P1's E0 run, 1/300 verdicts flip. **Decoding noise is therefore ≤ 0.3 pp at the verdict level.**

## Dev results (official BFCL checker; 95% bootstrap CIs; n = 300: 205 tool-required, 95 no-tool)

| Metric | E0 | E1 (0%) | **E2 (5%)** | E3 (10%) | E4 (20%) |
|---|---|---|---|---|---|
| **Official accuracy** | 71.0 [65.7, 76.0] | 57.3 [51.7, 63.0] | **76.7 [71.7, 81.3]** | 77.0 [72.3, 82.0] | 73.7 [68.7, 78.7] |
| Macro accuracy (10 categories) | 70.5 | 64.8 | **78.5** | 76.2 | 71.4 |
| Tool-required accuracy | 73.7 | 76.6 | **77.1** | 72.2 | 67.3 |
| No-tool accuracy | 65.3 | 15.8 | 75.8 | 87.4 | 87.4 |
| Tool selection accuracy (among tool-required) | 93.7 | 95.1 | 93.2 | 90.7 | 86.8 |
| Argument value accuracy (name-matched calls) | 82.3 | 84.2 | **85.8** | 83.3 | 81.6 |
| Joint tool + argument accuracy | 73.7 | 76.6 | 77.1 | 72.2 | 67.3 |
| Accuracy on tool-required samples where a call was made | 74.4 | 76.6 | **78.6** | 74.7 | 73.8 |
| Parallel-call accuracy (44 samples) | 70.5 | 77.3 | 77.3 | 72.7 | 70.5 |
| JSON validity | 99.7 | 99.2 | 100 | 100 | 100 |
| Schema validity | 92.7 | 90.5 | 95.2 | 96.3 | 95.1 |
| Hallucinated-tool rate (per call) | 1.9 | 3.7 | 0.3 | 0 | 0 |
| Unnecessary-call rate (no-tool samples) | 34.7 | 84.2 | 24.2 | 12.6 | 12.6 |
| Missing-call rate (tool-required samples) | 1.0 | 0 | 2.0 | 3.4 | 8.8 |
| Truncation rate | 0 | 0 | 0 | 0 | 0 |
| Mean prompt / output tokens | 662 / 60.8 | 662 / 54.5 | 662 / 47.7 | 662 / 47.7 | 662 / 46.5 |
| Dev batch wall time (300 prompts) / output tok/s | 14.6 s / 1,250 | 13.6 s / 1,202 | 12.4 s / 1,155 | 12.4 s / 1,152 | 12.4 s / 1,127 |

### Tool invocation as binary classification (positive = at least one call)

| | TP | FN | FP | TN | Precision | Recall | F1 | Invocation rate |
|---|---|---|---|---|---|---|---|---|
| E0 | 203 | 2 | 33 | 62 | 0.860 | 0.990 | 0.921 | 78.7% |
| E1 | 205 | 0 | 80 | 15 | 0.719 | 1.000 | 0.837 | 95.0% |
| E2 | 201 | 4 | 23 | 72 | 0.897 | 0.980 | 0.937 | 74.7% |
| E3 | 198 | 7 | 12 | 83 | 0.943 | 0.966 | **0.954** | 70.0% |
| E4 | 187 | 18 | 12 | 83 | 0.940 | 0.912 | 0.926 | 66.3% |

### Paired comparison with E0 (same 300 samples)

| | Δ accuracy | 95% CI (paired bootstrap) | Fixed / broken | McNemar exact p | Δ tool-required | Δ no-tool |
|---|---|---|---|---|---|---|
| E1 | −13.7 pp | [−19.0, −8.3] | 16 / 57 | 1.5e-6 | +2.9 | −49.5 |
| **E2** | **+5.7 pp** | **[+1.7, +9.7]** | 29 / 12 | **0.012** | **+3.4** | +10.5 |
| E3 | +6.0 pp | [+1.3, +10.7] | 34 / 16 | 0.015 | −1.5 | +22.1 |
| E4 | +2.7 pp | [−2.3, +7.7] | 32 / 24 | 0.35 | −6.3 | +22.1 |

### Per-category dev accuracy (n per category in brackets)

| Category | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| simple_python [34] | 88.2 | 94.1 | 97.1 | 88.2 | 70.6 |
| multiple [16] | 100 | 100 | 100 | 93.8 | 81.2 |
| parallel [17] | 70.6 | 82.4 | 82.4 | 76.5 | 76.5 |
| parallel_multiple [17] | 88.2 | 82.4 | 82.4 | 82.4 | 82.4 |
| live_simple [21] | 90.5 | 85.7 | 85.7 | 81.0 | 85.7 |
| live_multiple [90] | 61.1 | 63.3 | 63.3 | 60.0 | 57.8 |
| live_parallel [5] | 40 | 60 | 60 | 60 | 40 |
| live_parallel_multiple [5] | 40 | 60 | 60 | 40 | 40 |
| irrelevance [20] | 60.0 | 0 | 80.0 | 95.0 | 95.0 |
| live_irrelevance [75] | 66.7 | 20.0 | 74.7 | 85.3 | 85.3 |

## Selection (pre-registered rule D-028, applied mechanically)

1. **Constraint:** tool-required accuracy ≥ 73.7 − 2 = 71.7 and JSON validity ≥ 99%.
   - E1 76.6 ✓, E2 77.1 ✓, E3 72.2 ✓, **E4 67.3 ✗** (excluded).
2. **Highest accuracy among eligible:** E3 (77.0). E2 (76.7) is within 1 pp, so they count as tied. The tie goes to the higher tool-required accuracy: **E2 (77.1 vs 72.2)**.
3. **Did the source perform poorly?** No. The best E2–E4 beats E1 on no-tool accuracy by far more than 5 pp (75.8 vs 15.8). So no alternative source was needed before scaling, and **When2Call at 5% goes to the 20k run**.

## Findings

1. **xLAM alone teaches "always call".** No-tool accuracy collapses from 65% to 16%; the model invokes on 95% of samples. Tool-required accuracy and argument quality rise slightly, but overall accuracy falls 13.7 pp. **No-tool data is mandatory with xLAM.**
2. **The no-tool ratio mostly moves the model's willingness to call.** Going from 5% to 20%:
   - recall falls 0.98 → 0.91 and invocation rate 74.7% → 66.3%;
   - tool selection drops 93.2 → 86.8 and argument accuracy 85.8 → 81.6.

   No-tool accuracy saturates at 87.4% from 10% on, while tool-required accuracy keeps falling.
3. **Over-generalised clarification causes the missing calls.** The calls E3 and E4 newly miss on tool-required samples are mostly requests for *optional* or defaultable parameters ("could you please specify the currency…", "…the duration…", "…the type of deck?"). That is When2Call's clarification type (51% of its rows) being applied where BFCL expects a call with defaults. Some refusals also switch language (Korean, Thai).
4. **At 5% there is a gain beyond tendency.**
   - On tool-required samples where the model calls, accuracy rises from 74.4% to 78.6%.
   - Argument errors fall from 41 to 33.
   - Hallucinated tools nearly vanish (1.9% → 0.3% of calls).

   See `P2_failure_transitions.md`.
5. **Caveats.**
   - Dev has 300 samples; neighbouring mixtures differ by less than the CIs. The selection rule was fixed in advance to avoid choosing on noise.
   - live_parallel and live_parallel_multiple have 5 dev samples each.
   - The ablation varies the ratio of one source with its natural type mix. Whether *no-suitable-tool-only* data at 10% would keep E3's no-tool gain without the missing calls was **not tested**; it is recommended as a follow-up.

Artifacts:
- `results/P2_ablation_metrics.json`: all metrics, per category, paired statistics.
- `results/P2_failure_transitions.csv`.
- Raw predictions, training summaries and GPU traces: `results/p2_runs/w2/`.
