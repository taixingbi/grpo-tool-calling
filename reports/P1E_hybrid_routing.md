# P1-E4 — Hybrid tool routing: retrieval → confidence gate → direct decision or LLM fallback

**Architecture.** User request → BM25 retrieval over the candidate registry → confidence gate, which either:
- returns the BM25 top-1 Tool ID directly;
- returns NO_CALL directly;
- or escalates internally to an LLM on the full set or the top-k subset.

Optionally, a second escalation from the 1.5B to the 7B when the 1.5B is not confident. Escalation is internal; the output is always NO_CALL or one Tool ID.

**Selection:** on P1-E dev only (42,720 gate / fallback configurations), with the rules frozen in D-070.

**Sets:** confirm core composite (1,491 items; K = 10 per item) and the scale track (200 bases × registry sizes 5 / 10 / 20 / 50 / 100).

**Numbers:** [`results/P1E_comparison.json`](../results/P1E_comparison.json) → `confirm.E4`, `confirm.gates.G3`.

**Figures:**
- [p1e_scalability.svg](figures/p1e_scalability.svg)
- [p1e_fallback_vs_accuracy.svg](figures/p1e_fallback_vs_accuracy.svg)
- [p1e_accuracy_cost.svg](figures/p1e_accuracy_cost.svg)
- [p1e_accuracy_latency.svg](figures/p1e_accuracy_latency.svg)

## 1. Selected hybrids (frozen on dev)

| Name | Rule (dev) | Configuration |
|---|---|---|
| **H_acc** (primary, gated) | best dev accuracy with ≤ 50% 7B use | BM25 top score ≥ 9.87 → return the BM25 top-1. Otherwise 1.5B (native + NO_CALL instruction, greedy, full candidate set); accept if max(P(call), 1 − P(call)) ≥ 0.99, else 7B (routing prompt, greedy) |
| H_cost | cheapest within 1 pp of the dev 7B | BM25 top ≥ 4.74 and top-1 − top-2 margin ≥ 2.91 → direct; else 1.5B (names, P(call) threshold) |
| H_no7b | best BM25-gate → 1.5B configuration | BM25 top ≥ 9.87 → direct; else 1.5B native + NO_CALL, threshold 0.92 |

No selected configuration uses the "direct NO_CALL" branch (the dev-selected lower threshold is −∞). NO_CALL decisions are always made by an LLM.

## 2. Confirm results, core composite (K = 10)

| Pipeline | Joint | NO_CALL acc. | Correct tool | Wrong tool | Direct (no LLM) | 1.5B use | 7B use | P50 / P95 / P99 latency (ms) | Illustrative $ / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| BM25 only (CPU, dev threshold) | 79.3 | 60.4 | 86.2 | 3.1 | 100% | 0 | 0 | 0.03 / 0.1 / 0.1 | 0.0000005 |
| bge-m3 only (CPU incl. query embedding) | 73.8 | 52.6 | 81.6 | 4.3 | 100% | 0 | 0 | 71 / 71 / 71 | 0.0032 |
| frozen 7B alone (**G3 reference**) | 85.9 | 88.0 | 85.0 | 5.1 | 0 | 0 | 100% | 216 / 262 / 276 | 0.0065 |
| 1.5B native + NO_CALL, threshold (P1-E1 selected) | 83.4 | 67.1 | 89.4 | 4.2 | 0 | 100% | 0 | 359 / 1,141 / 1,914 | 0.0031 |
| BM25 top-3 → 1.5B routing, threshold | 81.8 | 68.3 | 86.7 | 5.8 | 0 | 100% | 0 | 90 / 412 / 585 | 0.0011 |
| bge-m3 top-3 → 1.5B routing, threshold | 83.4 | 65.1 | 90.1 | 5.0 | 0 | 100% | 0 | 162 / 483 / 656 | 0.0043 |
| BM25 top-3 → 7B (ungated) | 88.5 | 87.5 | 88.8 | 1.7 | 0 | 0 | 100% | 186 / 214 / 222 | 0.0038 |
| BM25 top-5 → 7B (ungated) | 88.7 | 87.8 | 89.1 | 1.9 | 0 | 0 | 100% | 196 / 232 / 245 | 0.0046 |
| **H_acc** | **89.6** | 75.8 | **94.7** | 1.9 | 51.8% | 48.2% | **25.9%** | 0.1 / 845 / 1,431 | **0.0029** |
| H_no7b | 85.9 | 69.6 | 91.9 | 3.0 | 51.8% | 48.2% | 0 | 0.1 / 753 / 1,310 | 0.0015 |
| H_cost | 84.1 | 59.9 | 93.0 | 2.9 | 67.4% | 32.6% | 0 | 0.1 / 108 / 130 | 0.0005 |

**Candidate recall of BM25 top-k on the core composite:** 96.0% (k = 3), 97.1% (k = 5). For bge-m3: 99.3% and 99.9%.

**Paired differences vs the 7B** (cluster bootstrap):

| Pipeline | Δ joint | 95% CI |
|---|---:|---|
| H_acc | +3.8 pp | [+2.0, +5.4] |
| H_no7b | +0.1 pp | [−2.1, +2.2] |
| H_cost | −1.7 pp | [−4.0, +0.5] |

## 3. Pre-registered gate G3 (H_acc vs the 7B alone)

| Criterion | Target | Confirm | Verdict |
|---|---|---|---|
| (a) non-inferiority | CI lower > −2 pp | +3.8 [+2.0, +5.4]: **superior** | pass |
| (b) 7B invocation | ≤ 50% | 25.9% (−74%) | pass |
| (c) cost | below the 7B alone | $0.0029 vs $0.0065 per 1k (−55%); GPU-seconds 35 vs 78 per 1k | pass |
| (d) NO_CALL accuracy | ≥ 7B − 5 pp | **75.8 vs 88.0** (−12.2 pp) | **fail** |
| (e) cross-domain joint | ≥ 7B − 5 pp | 81.5 vs 82.0 | pass |
| **G3 overall** | | | **FAIL** (on d) |

**The trade:** the hybrid is more accurate than the 7B overall because it selects tools better (94.7 vs 85.0% correct tool). It gives up NO_CALL. Of the 401 NO_CALL items:

| Path | Wrong | Right |
|---|---:|---:|
| Accepted confident 1.5B decision | **48** | 35 |
| BM25 direct path (high lexical match, routed straight to its top-1) | **37** | — |
| Escalated to the 7B | 12 | 269 |

- **Main source:** an over-confident 1.5B, then the lexical direct path. Confidence ≥ 0.99 from the 1.5B is not reliable on NO_CALL items.
- **Dev already showed it:** the same failure appeared on dev (83.9 vs 93.2%).

## 4. An ungated pipeline does better on balance (descriptive)

| Measure | BM25 top-3 → 7B | 7B alone |
|---|---:|---:|
| Joint accuracy | **88.5%** | 85.9% |
| NO_CALL accuracy | 87.5% (within 0.5 pp) | 88.0% |
| Illustrative cost per 1k | $0.0038 (58%) | $0.0065 |
| P95 latency | 214 ms | 262 ms |

- **Dev agreed:** 89.2 vs 87.5%.
- **Not a gated configuration:** it is a pre-declared method family (D-069), but no selection rule targeted it. Its prominence here is decided after seeing confirm, and it should be confirmed independently before it is claimed as the recommended design.
- **What it doesn't do:** it uses the 7B on every request, so it does not reduce LLM usage.

## 5. Registry size (scale track, confirm, 200 bases per size)

| Registry size K | BM25 (core threshold) | 1.5B native thr, all K | 7B, all K | BM25 top-3 → 7B | BM25 top-5 → 1.5B native thr | bge-m3 top-5 → 1.5B native thr | H_acc(K)* | H_cost(K)* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 90.0 | 83.5 | 91.5 | 95.0 | 82.5 | 82.5 | 93.5 | 94.0 |
| 10 | 88.5 | 76.5 | 88.5 | 94.5 | 82.0 | 81.0 | 93.5 | 94.0 |
| 20 | 85.5 | 70.0 | 86.5 | 94.0 | 80.5 | 77.0 | 91.5 | 93.5 |
| 50 | 77.0 | 61.0 | 80.0 | 92.5 | 77.0 | 74.0 | 92.0 | 93.0 |
| 100 | 73.5 | 58.5 | 75.5 | **94.0** | 74.5 | 70.0 | 89.5 | 92.5 |

\* **Per-size selections:** H_acc(K) and H_cost(K) were selected separately for each K, on 100 dev bases each. They mostly use the BM25 gate alone or with a little 1.5B fallback (≤ 10.5%), and no 7B.
- **Overfitting:** their dev scores (98–99%) were heavily overfit, and confirm is 5–9 pp lower.
- **Easy NO_CALL:** scale-track NO_CALL items are dataset-labelled irrelevance only, which a per-K re-tuned BM25 threshold separates easily. Their high accuracy should not be read as general.

**Scaling findings:**
- **Every full-set LLM degrades with K:**

  | Router | K = 5 | K = 100 |
  |---|---:|---:|
  | 7B | 91.5 | 75.5 |
  | 1.5B (native, threshold) | 83.5 | 58.5 |

- **Retrieval before the LLM removes the degradation:** BM25 top-3 → 7B stays at 92.5–95% for every K.
- **Cost of the full set at K = 100:** the full-set 7B is 12× more expensive ($0.048 vs $0.0039 per 1k) and 3.7× slower at P95 (820 vs 221 ms).
- **bge-m3 retrieval** has higher candidate recall but gives the 1.5B equal (K = 5) or lower (K ≥ 10, by 1–4.5 pp) final accuracy than BM25 retrieval. An untested hypothesis: the semantically similar distractors it retrieves are harder for the 1.5B to separate.
- **BM25's NO_CALL threshold must be re-tuned per registry size.** With the K = 10 threshold, BM25 drops from 90.0% (K = 5) to 73.5% (K = 100). The cause is NO_CALL accuracy (68 → 20%), not tool selection (99 → 96%): larger registries give unrelated requests spuriously high top scores.

## 6. Answer

**Can hybrid routing match the 7B baseline at lower cost?**
- **On joint accuracy, yes; the registered gate fails:**
  - the gated hybrid exceeds the frozen 7B (+3.8 pp, CI excludes 0);
  - it uses the 7B on 26% of requests and costs about 55% less;
  - but it loses 12 pp of NO_CALL accuracy, so the pre-registered gate G3 fails.
- **Without any 7B,** a BM25 → 1.5B gate reaches parity with the 7B on joint accuracy (+0.1 pp [−2.1, +2.2]; non-inferiority at −2 pp not quite shown) at 23% of its cost, again with weaker NO_CALL (69.6%).
- **For large registries,** retrieval before the LLM is essential. BM25 top-3 → 7B is the most accurate and robust pipeline measured, at a fraction of the full-set cost.

## 7. Limitations

- **Latency is composed, not measured end to end:**
  - CPU retrieval time plus per-call single-stream LLM latencies, sampled by candidate-set size;
  - the 7B latencies come from the shared service under other load;
  - native-format calls include argument generation (≈ 45 tokens; early-stop estimate ≈ 180 ms instead of ≈ 345 ms at K = 10);
  - two-request methods are estimated at 1.1× the single request.
- **Costs are illustrative:**
  - $0.30 per GPU-hour, $0.04 per vCPU-hour;
  - GPU-seconds per call are derived from measured batch throughput (1.5B: P1-E window; 7B: P1-C shared-service run, an upper bound for a dedicated server).
- **Only one gate family** (BM25 score and margin) was searched. A gate that could return NO_CALL more safely (for example, from the 7B's or a calibrated 1.5B's P(call)) was not in the grid.
- **Cross-domain items** have no retrieval-subset outputs, so selected hybrids escalate on the full 10-tool set there. This was declared in the freeze.
