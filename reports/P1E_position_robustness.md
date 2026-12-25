# P1-E3 — Position bias and routing robustness (frozen Qwen2.5-1.5B; 7B as a reference)

## Design

**Items:** a fixed subset of single-gold K = 10 core items: 250 tool + 90 NO_CALL requests on confirm (100 + 40 on dev).

**Orders.** Each item is shown in 13 orders with **identical candidates**:
- **10 cyclic rotations**, so that the gold tool occupies every position exactly once;
- the reversed order;
- BM25-ranked order;
- the original random order.

**Analysis:** paired by request, with the bootstrap clustered by request. Selection and gates were fixed on dev (D-070).

**Data:** [`results/P1E_comparison.json`](../results/P1E_comparison.json) → `confirm.E3`, `confirm.gates.G2`. Figure: [p1e_position_sensitivity.svg](figures/p1e_position_sensitivity.svg).

**Methods:**
- routing prompt with opaque IDs (P1-C; greedy, constrained, P(call) threshold);
- position-neutral prompt (the routing prompt plus "the order carries no information; consider every tool equally");
- native format (greedy, constrained, threshold);
- majority vote over m = 5 or 10 evenly spaced rotations;
- the frozen 7B (descriptive only).

## 1. Accuracy by position of the correct tool (confirm, 250 tool requests × 10 rotations)

| Router | Pos 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Mean | Worst | First − last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B routing, greedy (P1-C) | 92.8 | 95.6 | 82.4 | 83.6 | 81.6 | 84.0 | 85.6 | 88.8 | 87.2 | **50.8** | 83.2 | 50.8 | **+42.0** |
| 1.5B routing, P(call) threshold | 91.6 | 93.6 | 81.6 | 83.6 | 81.2 | 83.6 | 84.0 | 85.6 | 85.2 | 50.4 | 82.0 | 50.4 | +41.2 |
| 1.5B position-neutral prompt | 92.8 | 95.2 | 85.6 | 86.8 | 82.8 | 86.0 | 87.6 | 89.6 | 89.2 | 51.6 | 84.7 | 51.6 | +41.2 |
| 1.5B native, greedy | 93.2 | 93.2 | 92.4 | 92.8 | 92.8 | 91.2 | 91.6 | 90.0 | 91.2 | 92.0 | **92.0** | 90.0 | **+1.2** |
| 1.5B native, threshold | 88.4 | 88.4 | 88.0 | 85.2 | 84.0 | 83.6 | 82.8 | 83.2 | 82.4 | 83.6 | 85.0 | 82.4 | +4.8 |
| **1.5B routing threshold, 5-permutation vote (selected)** | 91.6 | 91.6 | 90.4 | 90.8 | 90.4 | 89.2 | 91.6 | 90.4 | 92.0 | 90.8 | **90.9** | 89.2 | **+0.8** |
| 1.5B routing greedy, 10-permutation vote | 93.6 | 94.0 | 93.2 | 92.8 | 93.2 | 92.0 | 92.0 | 92.0 | 92.8 | 92.4 | 92.8 | 92.0 | +1.2 |
| *7B routing, greedy* | *91.2* | *94.0* | *90.0* | *89.2* | *81.2* | *83.6* | *86.8* | *89.2* | *87.6* | *89.2* | *88.2* | *81.2* | *+2.0* |

For the votes, "position" is the gold's position in the first voted order.

**Decision consistency** (same decision in all 10 rotations; tool + NO_CALL requests):

| Router | Consistent |
|---|---:|
| Routing greedy | 30% |
| Position-neutral prompt | 32% |
| Native greedy | 78% |
| 7B | 75% |

## 2. What the bias is

The P1-D swing (37 pp) **replicates on fresh data** (42 pp first-vs-last for the routing prompt with opaque IDs), and its shape is sharp:
- **Last position:** accuracy collapses at position 10 (50.8%).
- **Rest of the list:** a smaller dip at positions 3–6.
- **Error type:** of the 250 position-10 cases, 79 are wrong-tool, 32 invalid outputs and 12 missed calls.
- **Neighbour confusion:** 62 of the 79 wrong picks are the tool at position 8 or 9, directly before the gold. This looks like off-by-one ID copying rather than a semantic preference.

**Position-neutral prompting does nothing.** The gap stays at 41.2 pp; the CI of the paired gap difference spans 0.

**Retrieval-ranked ordering gives no semantic gain beyond position.**
- **Raw accuracy:** BM25 ordering raises accuracy to 93.2%.
- **Position-matched expectation:** BM25 puts the gold first in 232 of 250 items, so the rotation curve predicts 92.5%.
- **Conclusion:** the +0.7-pp residual is not distinguishable from zero. Retrieval-ranked ordering helps the 1.5B only by moving the gold early, which also makes it fragile when retrieval is wrong.

**The native format is nearly position-invariant** (gap 1.2 pp, per-position SD 1.0 pp). The bias belongs to the opaque-ID interface (see [P1E_native_format_analysis.md](P1E_native_format_analysis.md)), not to the model as such.

**The frozen 7B** has a small mid-list dip (position 5: 81%) and no last-position collapse.

## 3. Pre-registered gate G2 (selected: 5-permutation vote of the thresholded routing router, vs routing greedy)

| Criterion | Target | Confirm | Verdict |
|---|---|---|---|
| (a) first − last gap reduction | ≥ 50%, CI excludes 0 | 42.0 → 0.8 pp (−98%); paired difference −41.2 pp [−48.0, −34.4] | pass |
| (b) average tool accuracy | non-inferior (CI lower > −2 pp) | 90.9 vs 83.2%, +7.6 pp [+5.6, +9.6] | pass |
| (c) cost | reported | 5 prompts per routing decision (10 requests with the forced choice); ≈ 5 × 370 = 1,850 prompt tokens; GPU time and latency ≈ 5× a single call if run sequentially, ≈ 1× latency if the 5 prompts are batched | — |
| **G2 overall** | | | **PASS** |

**Joint accuracy, including NO_CALL items:** 85.4% vs 71.7% for routing greedy (mean over rotations), because the vote is taken over the thresholded router.

**Single-prompt alternative** (native threshold, 1 prompt, 2 requests), reported but not gated:
- **Gap:** reduced 89% (42.0 → 4.8 pp).
- **Average tool accuracy:** +1.7 pp [−2.6, +6.0], so non-inferiority is not shown.

## 4. Answer

**Can position bias be reduced without excessive overhead?**
- **Yes, the bias can be removed:** permutation voting removes it (gap 42 → 1 pp) and improves average accuracy by 7.6 pp, but costs 5× the compute.
- **The cheaper fix is the interface:** the native or name-based interface is almost position-invariant at no extra cost.
  - **Its weakness:** NO_CALL needs calibration.
  - **Single-prompt version:** in its thresholded form it keeps most of the robustness (gap 4.8 pp), but its average accuracy is not shown to be non-inferior.
- **Prompting alone does not help.**

**Limitations:**
- one candidate-set size (K = 10) and one model family;
- the vote spaces rotations evenly. Random permutations would behave similarly in expectation, but this was not tested;
- 250 tool requests, so CIs are about ±3–7 pp.
