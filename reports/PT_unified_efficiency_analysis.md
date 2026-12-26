# Paper 1 — UTRB-v1 efficiency analysis (D-094)

**Status of the numbers:**
- **Measured:** latency, throughput and tokens, each in the environment that produced the predictions.
- **Estimated:** costs.
- **Not normalised:** nothing is hardware-normalised, and no such claim is made.
- **Data:** `results/UTRB_efficiency.json`, produced by `utrb_efficiency.py`.
- **Figures:** `reports/figures/utrb_accuracy_vs_latency.svg`, `utrb_accuracy_vs_cost.svg`.

## Environments (why numbers are not directly comparable)

| Method class | Environment |
|---|---|
| 1.5B checkpoints | vLLM 0.17.1 on one RTX 3090 (24 GB), LoRA adapters, inside a maintenance window. Client: 48 concurrent workers on the workstation over an SSH tunnel. **N3 / N4 windows:** joint requests only. **D-094 window:** joint and forced requests interleaved, so per-request latency differs by window load, not by model. |
| Qwen 7B | The shared vLLM service (other users possible), 8 conservative workers |
| Kimi K3.1 | Bedrock us-east-1 over the internet, concurrency 4, 120 requests per minute client limit, internal reasoning |
| CPU routers | Workstation, one core. bge-m3-based routers include about 20 ms of request embedding on CPU. |


| Method | Environment | Latency p50 / p95 / p99 (s) | Throughput (items/s, producing run) | Prompt / output tokens (mean) | Est. cost per 1k decisions (USD) | Training GPU-h | Overall |
|---|---|---|---:|---|---:|---|---:|
| Uniform GRPO (N4, step 25) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.082 / 2.503 / 2.733 | 22.9 | 879.0 / 4.08 | 0.0202 | 0.9 | 72.2 |
| Label-anchoring GRPO (N4, step 25) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.078 / 2.531 / 2.8 | 22.9 | 879.0 / 4.08 | 0.0202 | 0.9 | 72.2 |
| Dynamic-sampling GRPO (N4, step 50) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.06 / 2.501 / 2.726 | 22.9 | 879.0 / 4.05 | 0.0202 | 0.9 | 72.0 |
| Hard-negative SFT (N3) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.042 / 2.482 / 2.709 | 22.8 | 879.0 / 4.0 | 0.0203 | 0.4 | 71.6 |
| Hard-negative SFT, merged (GRPO start) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.827 / 2.201 / 2.44 | 25.8 | 879.0 / 3.99 | 0.0179 | 0.4 | 71.2 |
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | Bedrock us-east-1, concurrency 4, 120 req/min client limit, internet | 0.673 / 4.231 / 11.034 | 1.715 | 965.7 / 213.7 | 7.504 | — | 69.4 |
| Original SFT seed 44 | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.167 / 1.935 / 2.229 | 20.9 | 879.0 / 4.29 | 0.0111 | 0.35 | 64.7 |
| SFT -> GRPO (D, step 50) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.157 / 1.854 / 2.133 | 21.6 | 879.0 / 4.32 | 0.0107 | 0.35 + ~0.2 (est.) | 64.1 |
| Filtered GRPO (D2, step 50) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.152 / 1.822 / 2.106 | 21.5 | 879.0 / 4.32 | 0.0108 | 0.35 + ~0.2 (est.) | 64.0 |
| Original SFT (seed 42) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.05 / 2.504 / 2.81 | 22.8 | 879.0 / 4.34 | 0.0203 | 0.35 | 63.8 |
| Original SFT seed 43 | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.143 / 1.813 / 2.178 | 21.6 | 879.0 / 4.3 | 0.0107 | 0.35 | 63.7 |
| Qwen2.5-7B-Instruct (shared service) | shared 7B vLLM service (other users possible) | 0.944 / 1.537 / 1.753 | 4.9 | 879.0 / 4.7 | 0.0472 | — | 62.4 |
| Matched-control SFT (N3) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.069 / 2.519 / 2.735 | 22.8 | 879.0 / 4.2 | 0.0203 | 0.39 | 60.4 |
| Curriculum SFT (N3) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.08 / 2.557 / 2.816 | 22.8 | 879.0 / 4.39 | 0.0203 | 0.3 | 56.3 |
| Extended GRPO (C, step 300) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.148 / 1.839 / 2.153 | 21.6 | 879.0 / 4.61 | 0.0107 | 1.22 | 55.7 |
| Original GRPO seed 43 (step 150) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.149 / 1.842 / 2.194 | 21.6 | 879.0 / 4.66 | 0.0107 | 0.61 | 54.8 |
| Original GRPO seed 44 (step 150) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.149 / 1.864 / 2.3 | 21.6 | 879.0 / 4.66 | 0.0107 | 0.61 | 54.6 |
| Original GRPO from base (C, step 150) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 2.049 / 2.604 / 3.042 | 22.7 | 879.0 / 4.72 | 0.0204 | 0.61 | 54.0 |
| bge-m3 embedding routing | workstation CPU, one core | 0.020055 / — / — | 18315.0 | — / — | 0.0 | — | 53.8 |
| Supervised two-stage LR, lexical + bge-m3 features | workstation CPU, one core | 0.02079 / — / — | 1266.0 | — / — | 0.0 | — | 50.6 |
| Qwen2.5-1.5B-Instruct (base) | vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window | 1.817 / 2.322 / 2.977 | 25.5 | 879.0 / 4.7 | 0.0182 | — | 50.4 |
| Supervised two-stage LR, lexical features | workstation CPU, one core | 0.000731 / — / — | 1367.0 | — / — | 0.0 | — | 48.1 |
| BM25 lexical routing | workstation CPU, one core | 0.000318 / — / — | 3142.0 | — / — | 0.0 | — | 47.9 |
| Keyword overlap routing | workstation CPU, one core | 0.000265 / — / — | 3772.0 | — / — | 0.0 | — | 42.2 |
| Random (NO_CALL at the training prior) | workstation CPU, one core | 2e-06 / — / — | 476190.0 | — / — | 0.0 | — | 11.9 |
| Random (uniform over candidates + NO_CALL) | workstation CPU, one core | 3e-06 / — / — | 384615.0 | — / — | 0.0 | — | 6.9 |

Local cost: PT-F4 formula, $0.50 per GPU-hour at 30% utilisation / measured joint requests per second (estimate). Kimi: measured tokens × Kimi K3 list prices (K3.1 unlisted; proxy, not billing). 7B: shared service at 8 conservative workers (indicative). Local latency depends on the window's load (48 workers; joint + forced requests interleaved in the D-094 window), so it is comparable only within one window.

**GPU memory:**
- **1.5B serving:** vLLM reserves 0.85 of the GPU; peak 21,955 MiB in the window. The model itself needs about 3.1 GB of bf16 weights plus a 37 MB LoRA (PT-F4).
- **7B:** about 15 GB of weights, about 20 GB resident on the shared service.

**Training GPU-hours** (single RTX 3090):
- **Original SFT:** 0.35 per seed.
- **Original GRPO (150 steps):** 0.61 per seed.
- **Extended GRPO:** about 1.2.
- **N3 SFT arms:** 0.30–0.40.
- **N4 GRPO arms:** 0.40 (the S-HN start) + 0.5.
- **SFT → GRPO / filtered GRPO:** the SFT run + about 0.2 (estimated).

## Accuracy vs latency and cost

| Method | Overall | Correct tool | Latency p50 (s; environment-specific) | Est. cost per 1,000 decisions |
|---|---:|---:|---:|---:|
| Anchoring / uniform GRPO (1.5B) | 72.2 | 74.7 | 2.08 (N4 window load) | ≈ $0.020 |
| Calibrated hard-negative SFT (1.5B; derived, 1 forward + threshold) | 71.9 | 72.2 | as S-HN | ≈ $0.020 |
| Original SFT (1.5B) | 63.8 | 81.6 | 2.05 (N3 window load) / 1.14–1.17 for seeds 43 / 44 (D-094 window) | ≈ $0.011–0.020 |
| Kimi K3.1 | 69.4 | 90.9 | 0.67 (successful attempt; p99 11.0) | **≈ $7.50** (proxy pricing) |
| Qwen 7B (shared) | 62.4 | 76.9 | 0.94 | ≈ $0.047 (indicative; 8 workers) |
| bge-m3 router (CPU) | 53.8 | 70.7 | 0.020 | ≈ $0 |
| BM25 (CPU) | 47.9 | 64.6 | 0.0003 | ≈ $0 |

## RQ7: trade-offs

- **Cheapest strong option (local):** a post-trained 1.5B with a call threshold reaches the best UTRB-v1 overall accuracy (72.2), at an estimated $0.01–0.02 per 1,000 decisions on one owned GPU. That is about 375× below Kimi's proxy cost ($7.50 / $0.020).
- **Best tool selection: Kimi** (90.9 correct tool; 97.5 on unambiguous high density).
  - It costs about $7.50 per 1,000 decisions at proxy prices.
  - Its p99 latency is 11 s under the client rate limit.
  - It ignores UTRB's NO_CALL convention.
  - For deployments where the right tool matters more than abstention, it is the accuracy leader; for UTRB's joint metric it is not.
- **Dominated:**
  - The 7B is dominated by the post-trained 1.5B: higher cost, lower accuracy on every metric.
  - The CPU routers are nearly free but 18–24 pp below the post-trained 1.5B overall. They are also disadvantaged by construction (UTRB candidates include BM25- and embedding-mined distractors; [comparison](PT_unified_comparison.md)).
- **Latency is environment-bound:** local latency is dominated by the 48-worker window load (1.1–2.1 s p50). PT-F4 measured 89–198 ms single-request latency for the 1.5B. These numbers support a cost ranking, not a latency ranking across environments.
