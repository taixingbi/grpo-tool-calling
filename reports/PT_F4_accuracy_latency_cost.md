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
| **Kimi K3.1** (measured, D-082 / D-083) | **97.1** | 92.6 | **90.7** | **82.3** (matched prompt) |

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
| **Kimi K3.1** (Bedrock, measured tokens × Kimi K3 standard prices) | — | **$3.14** (Paper 1 confirm, measured) / $4.48 (P1-B) / $7.42 (scale items) | — | — |

**Deployment:**

| Router | Requirements |
|---|---|
| 1.5B router | about 3.1 GB bf16 weights + a 37 MB LoRA adapter; fits a single 8–24 GB GPU; vLLM; no external API |
| 7B | about 15 GB weights (the shared service uses about 20 GB with KV cache) |
| Kimi | Bedrock access, network egress, per-token billing, a quota (1 M tokens / min), non-deterministic decoding |

**Pareto set:**
- **On the primary 1,388 items vs reference cost: {Base, SFT}.** SFT (97.3%, $0.0066 / 1k) dominates Kimi (97.1%, $3.14 / 1k), but the accuracy difference is within CI (+0.2 [−0.7, +1.1]).
- **On all 1,688 items (including hard): {Base, SFT, SFT → GRPO, Kimi}.** Kimi is the most accurate (96.0 vs 93.6%) at about 480× the cost.
- **Dominated:** GRPO, SFT + GRPO and the 7B are dominated by SFT; SFT + GRPO only by a hair (−0.03 pp at +4% cost).

**Kimi latency on the Paper 1 confirm items:** P50 586 ms (601 ms including retries), P95 1,040 ms (2,921 ms), P99 3.0 s (6.7 s), at concurrency 4.

## 4. Answer (measured, D-082)

**On identical Paper 1 routing tasks (1,388 primary items), the specialised SFT 1.5B router matches Kimi K3.1:**
- **Accuracy:** 97.3 vs 97.1%, Δ +0.2 [−0.7, +1.1], non-inferior within 1 pp.
- **Latency:** about **5×** lower at P50 (118 vs 586–661 ms).
- **Cost:** about **480×** lower per decision ($0.0066 vs $3.14 per 1,000 at the reference assumptions).

**It does not match Kimi** on hard semantic distractors (76.8 vs 90.7%) or on large candidate sets (K = 100: 71.9 vs 82.3%, matched prompt, −10.4 pp [−15.4, −5.7]). Those remain the cases where the frontier model's extra capability pays.

**Kimi cost and latency by K** (matched scale run, D-083): $3.07 → $12.19 per 1,000 decisions and P50 596 → 768 ms from K = 5 to 100. See PT-F2.
