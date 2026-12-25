# P1-E — Accuracy, latency and cost trade-offs

**Scope:** routing decisions only; no tool execution or argument use. P1-E confirm core composite (1,491 requests, K = 10) unless noted.

**Measured vs estimated:**

| Quantity | Status |
|---|---|
| Accuracies, token counts, CPU time per request, single-stream LLM latencies, batch throughputs | **Measured** |
| Pipeline latency percentiles | **Composed** from measured parts |
| Dollar costs | **Illustrative** |

**Figures:**
- [p1e_accuracy_cost.svg](figures/p1e_accuracy_cost.svg)
- [p1e_accuracy_latency.svg](figures/p1e_accuracy_latency.svg)
- [p1e_fallback_vs_accuracy.svg](figures/p1e_fallback_vs_accuracy.svg)
- [p1e_scalability.svg](figures/p1e_scalability.svg)

## 1. Resource measurements

| Component | Measurement | Source |
|---|---|---|
| BM25 scoring over the candidate set | 0.04 ms CPU per request (K = 10); 0.08 ms mean over K = 5–100; one workstation core | `p1e_cpu.py` |
| bge-m3 request embedding, CPU | P50 69 / P95 89 / P99 119 ms with 4 threads (node CPU, 100 queries); 0.28 vCPU-s per request | `scripts/gpu/embed_latency_cpu.py` |
| bge-m3, GPU batch | 3,665 texts in 2.6 s (0.7 ms per text), peak 3.7 GB | window embed job |
| 1.5B, one RTX 3090, single stream, K = 10 | routing P50 87 / P95 118 / P99 129 ms; native (full arguments, ≈ 45 tokens) P50 345 / P95 1,045 / P99 1,526 ms; native stopped after the name ≈ 181 ms (linear-fit estimate) | latency suite |
| 1.5B, batch | 22,015 (A + B) rows in 589 s across 7 conditions (37 rows/s, mean prompt 500 tokens); peak GPU memory 21.5 GB (vLLM, 0.85 utilisation cap); mean GPU utilisation 91% over 36 min | window logs |
| 7B, shared service, single stream, K = 10 | P50 218 / P95 262 / P99 272 ms (shared with other users' traffic) | latency suite |
| 7B, batch | 8.66 req/s at 8 workers (P1-C); 11 rows/s at 6 workers (P1-E) | run metadata |

**How latency scales with K:**

| Router | K = 3 | K = 100 |
|---|---:|---:|
| 1.5B routing, P50 | 82 ms | 230 ms |
| 7B, P50 | 187 ms | 749 ms |

**Cost model:**
- **Prices:** $0.30 per GPU-hour (RTX 3090 class) and $0.04 per vCPU-hour. Both are assumptions for comparison, not quotes.
- **GPU-seconds per LLM call:** prompt tokens × (measured batch seconds per prompt token).
  - **1.5B:** 5.4 × 10⁻⁵ s per token, from the P1-E main job.
  - **7B:** 2.1 × 10⁻⁴ s per token, from the P1-C run on the shared service. Not saturated, so this is an upper bound for a dedicated server.
- **CPU:** CPU-seconds × the vCPU price. CPU is cheap but not free. Embedding retrieval on CPU costs more than a 1.5B GPU call.

## 2. Confirm trade-off table (core composite)

| Pipeline | Joint | NO_CALL | P95 latency (ms) | GPU-s / 1k requests | CPU-s / 1k | Illustrative $ / 1k | 7B calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 79.3 | 60.4 | 0.1 | 0 | 0.04 | 0.0000005 | 0 |
| bge-m3 only | 73.8 | 52.6 | 71 | 0 | 284 | 0.0032 | 0 |
| 1.5B routing, greedy | 68.3 | 35.7 | 118 | 19.8 | — | 0.0017 | 0 |
| 1.5B native + NO_CALL, threshold | 83.4 | 67.1 | 1,141 | 37.5 | — | 0.0031 | 0 |
| H_cost (BM25 gate → 1.5B names) | 84.1 | 59.9 | 108 | 6.2 | 0.04 | **0.0005** | 0 |
| H_no7b (BM25 gate → 1.5B native) | 85.9 | 69.6 | 753 | 17.8 | 0.04 | 0.0015 | 0 |
| H_acc (BM25 → 1.5B → 7B) | **89.6** | 75.8 | 845 | 35.2 | 0.04 | 0.0029 | 26% |
| BM25 top-3 → 7B | 88.5 | 87.5 | **214** | 45.2 | 0.04 | 0.0038 | 100% |
| 7B alone | 85.9 | **88.0** | 262 | 77.6 | — | 0.0065 | 100% |

Native-format P95 latencies include argument generation, which a router does not need (stop after the name: ≈ 2× faster).

## 3. Pareto frontiers (confirm)

**Accuracy vs cost:**

| Point | Joint accuracy | $ / 1k |
|---|---:|---:|
| BM25 | 79.3% | ≈ 0 |
| H_cost | 84.1% | 0.0005 |
| H_no7b | 85.9% | 0.0015 |
| H_acc | 89.6% | 0.0029 |

- **The 7B alone is dominated:** H_no7b matches it at 23% of its cost, and H_acc beats it at 45%.
- **BM25 top-3 → 7B** lies just off the frontier (−1.1 pp vs H_acc at 1.3× the cost), but has the best NO_CALL accuracy of any cheap configuration.

**Accuracy vs P95 latency:**

| Point | Joint accuracy | P95 latency |
|---|---:|---:|
| BM25 | 79.3% | 0.1 ms |
| H_cost | 84.1% | 108 ms |
| BM25 top-3 → 7B | 88.5% | 214 ms |
| H_acc | 89.6% | 845 ms |

- **H_acc's tail latency** comes from the native-format 1.5B generating arguments.
- **With early stopping** it would likely move close to the 7B's P95. This is an estimate, not measured.

**Fallback rate vs accuracy** (dev gate grid, figure):
- **Escalating 25–50% of requests** to an LLM captures most of the achievable gain.
- **Near-full escalation gains nothing:** above about 50% escalation, dev accuracy stays flat or falls slightly (for example, BM25 gate → 7B: 90.8% at 45% escalation vs 89.7% at 95%).

## 4. Registry size (scale track, confirm)

| | K = 5 | K = 100 |
|---|---:|---:|
| **Full-set 7B cost per 1k** | $0.0048 | $0.048 (10× the K = 5 cost) |
| **Full-set 7B P95 latency** | 239 ms | 820 ms |
| **Full-set 7B accuracy** | 91.5% | 75.5% |
| **BM25 top-3 → 7B** | $0.0039, 221 ms | $0.0039, 221 ms, **94.0%** |

**Retrieval first is the decisive design choice for large registries:** BM25 top-3 → 7B has constant cost and latency, and keeps 94.0% accuracy at K = 100.

## 5. Caveats

- **Pipeline latencies are composed** from per-call single-stream measurements, not measured end to end. Concurrency and queueing are not modelled.
- **The 7B was measured on a shared service** with concurrent external load. Its cost basis is a non-saturated run.
- **Two-request methods** (forced choice plus first-token probability) are estimated at 1.15× GPU time and 1.1× latency. With prefix caching, the second request re-uses the prompt.
- **No real dollar prices** were used anywhere, and no paid API was called.
