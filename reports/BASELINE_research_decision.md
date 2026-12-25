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

## 2. Outcome (measured; details in [BASELINE_frontier_model.md](BASELINE_frontier_model.md))

| Criterion | Threshold (A / C) | Kimi K3.1 | Status |
|---|---|---:|---|
| Core joint accuracy | ≥ 97 / < 90 | 93.8 [93.1, 94.5] | between |
| Hard | ≥ 95 / < 85 | 89.5 [86.8, 91.7] | between |
| **NO_CALL (core)** | ≥ 95 / < 90 | **85.2** [83.0, 87.1] | **C triggered** |
| Unseen families | ≥ 95 / < 85 | 89.7 [88.1, 91.2] | between |
| **K = 100** | ≥ 95 / < 85 | **82.7** [78.0, 86.5] | **C triggered** |
| Latency P50 / P95 (total) | ≤ 300 / ≤ 1,000 ms | 620 / 3,077 ms | limit exceeded |
| Cost per 1,000 decisions | ≤ $0.50 | $4.48 | limit exceeded |

### Pre-registered outcome: **C — significant routing problems remain**, with two qualifications

1. **The large-candidate-set failure is real.**
   - **Errors:** wrong-tool choices among 50–100 candidates (108 scale wrong-tool errors; K = 100 at 82.7%), plus wrong tools on hard lexical distractors (89.5%).
   - **Labels:** these are tool-selection errors on items with a single dataset gold.
   - **Comparison:** the frontier model is much better here than any Baseline router (+20 pp over the 7B at K = 100), but not near-perfect.
2. **The NO_CALL shortfall is partly inconclusive.**
   - **No better than the 7B:** Kimi K3.1 is **not better than the frozen Qwen2.5-7B** on NO_CALL (+0.4 pp [−1.6, +2.4]).
   - **Where the errors fall:** its unnecessary calls concentrate on dataset-supplied irrelevance labels (82.0% correct on 644 such items), which no human has verified.
   - **Two readings remain possible:** these items may contain label ambiguity (a listed tool that arguably fits), or genuine over-calling. Without human annotation this component is **inconclusive**.
3. **Even where accuracy is strong, the efficiency limits for an inline router are exceeded.** P50 is 620 ms and P95 3.1 s including throttling retries, at $4.48 per 1,000 decisions, against about 85 ms locally for a 1.5B router (illustrative, different configuration).

**Answer to "Has tool routing already been solved by a strong frontier LLM?"** **No**, not on this benchmark:
- **Where it stands:** a strong frontier model closes most of the gap on ordinary, hard and unseen-family items (93.8% core).
- **What remains open:** NO_CALL decisions (no better than a 7B) and very large candidate sets.
- **Cost:** it does so at 7× the latency and a non-trivial per-decision cost.

### Recommendation (from the pre-registered outcome mapping)

1. **Paper 1 stays scientifically justified, but reframed:**
   - **from** "can post-training improve routing accuracy?" (largely yes, D-076 / D-079)
   - **to** "**can a small specialised router match or beat a frontier LLM on the routing decisions that remain hard (NO_CALL, large candidate sets, semantic distractors) at a fraction of the latency and cost?**"
   - **Method:** SFT is the primary method. GRPO is not assumed necessary: it added nothing after SFT in Paper 1.
2. **Required before any frontier-vs-trained claim: a paired comparison on the same items.**
   - **What:** a separately registered evaluation of Kimi K3.1 on the Paper 1 confirm split (1,688 items; about $8 at the measured cost), and/or the trained Paper 1 routers on P1-B. This has **not** been run.
   - **Why it matters:** raw percentages across different datasets (Paper 1 SFT 97.3% on PT confirm vs Kimi 93.8% on P1-B core) are **not comparable**.
3. **Human annotation of the NO_CALL and hard items** (the packet exists) is needed to separate label noise from model error, for the frontier model and the trained routers alike.
4. **No training is resumed automatically.** Granite, longer GRPO, additional SFT and Paper 2 wait for the user's decision.
