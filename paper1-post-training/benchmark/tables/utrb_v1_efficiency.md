# UTRB-v1 efficiency (MEASURED in different environments; costs ESTIMATED; not hardware-normalised)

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
