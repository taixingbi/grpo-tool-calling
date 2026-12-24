# Paper 1 — Production efficiency of tool routers

**Sources:** run metadata under `results/paper1_runs/` (gitignored); aggregates in [`results/P1_routing_comparison.json`](../results/P1_routing_comparison.json) (`latency`).

**Measurement conditions:**
- **Hardware:** one RTX 3090 (24 GB) running vLLM 0.17.1; the workstation (Apple Silicon) acts as client over an SSH tunnel, so network time is included in the LLM latencies.
- **Sequential latency:** 200 confirm items (seen / unseen tracks, K = 10), one request at a time.
- **Throughput:** the full dev + confirm suite (8,000 items, K = 1–100, mixed).

## Router interface

```
route(request, candidates=[{tool_id, name, description}, ...]) -> "NO_CALL" | tool_id
```

- Implemented by every router in `paper1-tool-routing/routing/` (`core.Router`, `baselines.*Router`, `llm.render/parse`).
- The router never executes tools.
- Argument generation, authorization, execution and answer generation are downstream components outside this interface. Routing metrics therefore say nothing about end-to-end agent quality.

## Measurements

| Router | Joint acc. (confirm) | P50 latency | P95 latency | Throughput (requests / s) | Mean input tokens | Mean output tokens | GPU memory |
|---|---:|---:|---:|---:|---:|---:|---|
| keyword | 70.9 | 0.06 ms | — | ≈ 16,000 per CPU core | — | — | none |
| BM25 | 77.5 | 0.07 ms | — | ≈ 14,000 per CPU core | — | — | none |
| embedding (bge-m3; tool vectors cached) | 71.9 | 0.012 ms + one query embedding | — | query embedding about 1,800 texts / s batched on the GPU | — | — | 2.2 GB (bge-m3, fp16) |
| supervised LR + emb | 70.2 | 0.19 ms + query embedding | — | ≈ 5,000 per core | — | — | (embedding) |
| Qwen-1.5B routing prompt, zero-shot | 67.6 | **84 ms** | **107 ms** | 42.2 (32 concurrent) | 562 | 6.1 | 3.1 GB weights (bf16); vLLM reserved 21.5 GB at `gpu-memory-utilization 0.85` |
| Qwen-1.5B routing prompt, 3-shot | 65.5 | 94 ms | 126 ms | 38.9 | 1,147 | 6.1 | same |
| Qwen-1.5B native format | 76.4 | not measured sequentially | — | 17.5 | 958 | 47.7 | same |
| **Qwen-7B routing prompt, zero-shot** | **83.4** | **226 ms** | **328 ms** | 8.7 (8 concurrent; shared service) | 562 | 5.3 | 15.2 GB weights (fp16); shared service holds 20.2 GB |

**Peak memory** during the 1.5B windows was 21.5 GB. This is vLLM's pre-allocated KV cache, not a requirement: a 1.5B router fits comfortably next to other workloads at a lower utilization setting. GPU utilization averaged about 95% while serving.

## Estimated inference cost (illustrative)

Cost per 1,000 requests ≈ GPU price per hour ÷ 3,600 ÷ throughput × 1,000.

- **Assumed price:** a rental price of **$0.30 per GPU-hour** for an RTX 3090-class GPU. This is an assumption for comparison, not a quoted price.
- **Throughputs:** measured at different concurrency (1.5B: 32 concurrent on a dedicated GPU; 7B: 8 concurrent on a shared service), so the 7B figure is an upper bound on its cost.

| Router | $ / 1,000 requests at $0.30 / GPU-h | Relative to the 1.5B zero-shot |
|---|---:|---:|
| BM25 / keyword (CPU) | ≈ $0.00001 (CPU) | ≈ 0 |
| Qwen-1.5B zero-shot | $0.0020 | 1× |
| Qwen-1.5B native format | $0.0048 | 2.4× |
| Qwen-7B zero-shot | ≤ $0.0096 | ≤ 4.9× |

## Accuracy vs cost

| Comparison | Accuracy | Latency (P50) | Cost |
|---|---|---|---|
| BM25 vs everything else | 77.5% at about 0.07 ms on a CPU | — | essentially free |
| Qwen-7B vs BM25 | +5.9 pp [+4.6, +7.3] | about 3,000× slower (226 ms) | a GPU |
| Qwen-1.5B (routing prompt) vs BM25 | 9.9 pp *less* accurate | slower | more expensive |
| Qwen-1.5B (native format) vs BM25 | statistically indistinguishable overall (−1.1 pp [−2.6, +0.5]); +7.6 pp on similar-distractor sets and +9.8 pp on other request families | — | 2.4× the 1.5B routing-prompt cost |

**Answer to the production question.** A small, *untrained* 1.5B router is **not** sufficient as a general-purpose router: it over-calls (NO_CALL accuracy 43%) and is position-sensitive. It is a reasonable second stage only where lexical routing is weak, for semantically similar tools and other request families.

Whether a small *specialized* (trained) router can close the gap to the 7B at a fraction of its cost is the Paper 2 question. The historical SFT checkpoints reach 84% here, but on contaminated data, so they only motivate that question.

## Scaling with registry size

From [P1D_routing_robustness.md](P1D_routing_robustness.md):

- **Prompt length** grows linearly with K: about 400 tokens at K = 10, about 3,500 at K = 100.
- **LLM cost and latency** grow with it, and accuracy falls (7B: 83.7% → 62.7%).
- **Retrieval filtering** (BM25 top-5 → 7B) keeps prompts at K = 5 size and recovers 75.0% at K = 100. It is the cheaper and more accurate configuration for large registries.

## GPU usage for Paper 1

| Window | Content | Shared-vLLM downtime |
|---|---|---:|
| p1 w1 (aborted) | bge-m3 embeddings (21,929 texts in 12.3 s); the first LLM job failed on a client URL bug, so the window released and restored | 398 s |
| p1 w1b | frozen 1.5B (zero / few / native, robustness, retrieval, latency), E2, T3s43 | 2,713 s |
| 7B runs | on the running shared service (no downtime); about 20 min at 99% utilization | 0 |

Every restore was verified: health 200, `/v1/models` serving Qwen2.5-7B-Instruct, test inference, and 20,205 MiB on the GPU.
