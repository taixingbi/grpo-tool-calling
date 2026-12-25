# Paper 1 — PT-F4: accuracy, latency and cost

**Decision:** D-081.

**Status:**
- **Measured:** local latency and throughput (window F1, one RTX 3090, vLLM 0.17.1).
- **Shared service:** the frozen 7B was measured on the shared service.
- **Kimi:** measured on the same 200 scale items in the D-080 run (Tool-ID prompt, concurrency 4).
- **Assumptions:** cost figures are **estimates** under the stated assumptions.

**Data and figure:**
- data: `results/PT_F_comparison.json` (`F4`);
- figure: [`pt_f_accuracy_cost.svg`](figures/pt_f_accuracy_cost.svg).

## 1. Accuracy

| Method | Paper 1 confirm, primary (1,388) | NO_CALL accuracy | Hard (300) | Scale K = 100 (300) |
|---|---:|---:|---:|---:|
| Base 1.5B | 90.2 | 82.9 | 56.3 | 50.7 |
| **SFT 1.5B** (3 seeds) | **97.3 ± 0.5** | **96.4** | **76.8** | **71.9** |
| GRPO 1.5B (3 seeds) | 94.4 ± 0.6 | 91.0 | 63.6 | 57.4 |
| SFT + GRPO 1.5B | 97.3 | 96.6 | 78.3 | 71.3 |
| Frozen 7B | 94.5 | 95.5 | 70.3 | 68.0 |
| Kimi K3.1 | **not measured** (blocked) | — | — | *82.7 (Tool-ID prompt, descriptive)* |

**Where the numbers come from:**
- NO_CALL accuracy: primary-composite NO_CALL items.
- Scale: Paper 1 name interface except where marked.

## 2. Latency (single stream, one request at a time; 200 scale items, K = 5–100, mean 869 prompt tokens)

| Method | P50 | P95 | P99 | Setting |
|---|---:|---:|---:|---|
| Base 1.5B | 112 ms | 199 ms | 259 ms | dedicated RTX 3090, vLLM |
| SFT 1.5B (LoRA adapter) | 118 ms | 228 ms | 281 ms | same |
| GRPO 1.5B (LoRA adapter) | 104 ms | 219 ms | 244 ms | same |
| Frozen 7B | 233 ms | 562 ms | 655 ms | **shared** service (other users possible) |
| Kimi K3.1 (same 200 items) | 661 ms (691 incl. retries) | 2,437 ms (3,605) | 6,496 ms | Bedrock, us-east-1 cross-Region profile, concurrency 4, Tool-ID prompt |

**Notes on comparability:**
- SFT P50 rises from 89 ms (K = 5) to 198 ms (K = 100).
- Local and Bedrock latencies are end-to-end from the workstation, but the network paths differ (local requests go through an SSH tunnel to the node; Bedrock over the internet). **Not a strictly identical measurement setup.**

**Batched throughput (measured):**

| Method | Paper 1-style prompts (≈ 380 tokens) | Scale mix |
|---|---:|---:|
| Base 1.5B | 74.4 req/s | 25.9 req/s |
| SFT adapter | 70.2 req/s | 22.8 req/s |
| GRPO adapter | 52.9 req/s | — |
| SFT + GRPO, merged + adapter | 67.6 req/s | — |
| 7B, shared service (16 client workers) | 17.6 req/s | — |
| Kimi | 1.94 req/s (bounded by the 120 / min client limit) | — |

## 3. Cost per 1,000 routing decisions

**Local formula:** cost = GPU price per hour / (throughput × 3,600 × utilisation) × 1,000. GPU prices are **assumptions** (owned GPUs are not free: power, depreciation, operations):

| Method | $0.25 / h @ 100% | $0.50 / h @ 30% (reference) | $1.00 / h @ 30% | $2.00 / h @ 10% (worst case) |
|---|---:|---:|---:|---:|
| Base 1.5B | $0.0009 | $0.0062 | $0.0124 | $0.075 |
| **SFT 1.5B** | $0.0010 | **$0.0066** | $0.0132 | $0.079 |
| GRPO 1.5B | $0.0013 | $0.0088 | $0.0175 | $0.105 |
| SFT + GRPO | $0.0010 | $0.0069 | $0.0137 | $0.082 |
| 7B (throughput indicative) | $0.0040 | $0.0263 | $0.0526 | $0.316 |
| **Kimi K3.1** (Bedrock, estimated at Kimi K3 standard prices) | — | **$3.63** (Paper 1 prompts, dry-run) / $4.48 (P1-B, measured tokens) / $7.42 (scale items) | — | — |

**Deployment:**

| Router | Requirements |
|---|---|
| 1.5B router | about 3.1 GB bf16 weights + a 37 MB LoRA adapter; fits a single 8–24 GB GPU; vLLM; no external API |
| 7B | about 15 GB weights (the shared service uses about 20 GB with KV cache) |
| Kimi | Bedrock access, network egress, per-token billing, a quota (1 M tokens / min), non-deterministic decoding |

**Pareto set** (accuracy on Paper 1 confirm vs reference cost): **{Base, SFT}**.
- **Dominated:** GRPO, SFT + GRPO and the 7B are dominated by SFT; SFT + GRPO only by a hair (−0.03 pp at +4% cost).
- **Kimi:** cannot be placed on this frontier until its accuracy on these items is measured. At a ≥ 500× higher estimated cost per decision, it would be Pareto-efficient only if it is more accurate than SFT (97.3%).

## 4. Answer (provisional, pending the paired Kimi run)

**Measured:**
- **Cost:** the specialised 1.5B SFT router is **500–1,100× cheaper per decision** than Kimi at the reference assumptions ($0.0066 vs $3.63–7.42 per 1,000).
- **Latency:** it is **about 5.6× faster** at P50 (118 vs 661 ms) and **about 11× faster at P95** on the same 200 items.

**Accuracy against Kimi on identical routing tasks: open.**
- **On the Baseline scale items:** Kimi is clearly ahead at large K (82.7% vs 71.9% at K = 100, with an interface difference).
- **On the Paper 1 confirm split:** no Kimi measurement exists. SFT beats the frozen 7B there (+2.8 pp [+1.7, +3.9]), and the 7B was 10 pp below Kimi on the Baseline core.
