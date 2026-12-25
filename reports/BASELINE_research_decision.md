# Baseline — Research decision: is tool routing already solved by a frontier LLM?

**Decision record:** D-080.

**Section 1** was written and committed **before** any frontier-model benchmark request on the Baseline confirm split. **Section 2** is filled in after the run.

## 1. Pre-registered decision criteria (frozen before the full run)

**Experiment:**
- **Router:** a single frozen frontier model (Kimi K3.1 on Amazon Bedrock; selection in [BASELINE_frontier_model.md](BASELINE_frontier_model.md)), used as a zero-shot router.
- **Benchmark:** the **original P1-B Baseline confirm benchmark** (5,600 items: 4,100 core + 1,500 candidate-scale variants; sha256 `46803f49`).
- **Protocol:** the original zero-shot routing prompt, Tool IDs, candidate order, labels and strict scorer.

**Nature of the evidence:** this confirm split was inspected before (D-066 / D-068), so the result is **an additional descriptive baseline comparison, not a new independent confirmation.**

**Tracks considered** (every one, not only overall accuracy):
- **hard:** lexically competitive distractors;
- **NO_CALL accuracy** (all core NO_CALL items);
- **unseen request families** (BFCL / When2Call-test / environment);
- **large candidate sets** (scale K = 50 and K = 100);
- **core joint accuracy.**

**Reference points** (same items, same protocol, from `results/P1_routing_comparison.json`):

| Router | Core joint accuracy |
|---|---:|
| Frozen Qwen2.5-7B, zero-shot | 83.4 |
| BM25 | 77.5 |
| Frozen Qwen2.5-1.5B, native format | 76.4 |
| Frozen Qwen2.5-1.5B, zero-shot | 67.6 |

**Outcome thresholds** (point estimates, end-to-end accuracy with API failures counted as wrong; Wilson 95% CIs are reported alongside):

| Outcome | Condition |
|---|---|
| **A — effectively solved** | core joint ≥ 97%, hard ≥ 95%, NO_CALL ≥ 95%, unseen families ≥ 95%, K = 100 ≥ 95% |
| **C — significant problems remain** | any of: hard < 85%, NO_CALL < 90%, unseen families < 85%, K = 100 < 85%, core joint < 90% |
| **B — strong accuracy but poor efficiency** | not C, and at least one efficiency limit is exceeded (below) |
| **Strong, efficient** | neither A nor C, and both efficiency limits are met. Recommendation: as for A, unless a deployment, privacy or offline requirement exists |

**Efficiency limits for an inline router** (one decision before every agent step):
- **Latency:** P50 ≤ 300 ms and P95 ≤ 1,000 ms end-to-end, including retries.
- **Cost:** ≤ $0.50 per 1,000 routing decisions at measured token use and the documented on-demand price.

**Comparison of efficiency:** local small-model serving numbers (Paper 1: Qwen2.5-1.5B LoRA, vLLM, one RTX 3090, about 85 ms single-stream P50) come from a different dataset and configuration. They are **illustrative only, not a paired comparison.**

**Inconclusive:**
- **Condition:** the remaining errors concentrate in items whose labels are rule-derived and unverified (hard distractors, gold-removed NO_CALL, dataset-irrelevance labels the model disputes).
- **How it is reported:** the result is "inconclusive / benchmark ceiling" rather than "solved" or "not solved".
- **Error sample:** error categories are reported by track and outcome type. No human judgement is claimed.

**Recommendations attached to each outcome** (from the research-priority update):
- **A:** stop accuracy-focused post-training unless there is an efficiency, privacy or deployment motivation.
- **B:** reframe Paper 1 as efficient specialised small-model routing (accuracy–latency–cost trade-off); test whether SFT alone suffices.
- **C:** categorise the failure modes; resume targeted Paper 1 experiments only where post-training can plausibly address them.

## 2. Outcome

*To be filled after the run* (see [BASELINE_frontier_model.md](BASELINE_frontier_model.md)).
