# Paper 1 — UTRB-v1 missing-inference execution (D-094)

**Scope (approved):** missing local inference on gpu-node-1; the Qwen 7B on the shared service; all traditional baselines; Kimi K3.1 on UTRB-v1 (hard cap $25).

**Not done:** no training, N9 (paused), confirm2 (sealed) or Paper 2.

## 1. Local checkpoints: maintenance window `utrb_w1` (gpu-node-1 only; gpu-node-2 never contacted)

| Item | Value |
|---|---|
| Pre-stop checks | Restore preflight passed (health 200, GPU 20,207 MiB). 338 GB disk free. All 8 adapter sha256 values and the merged-SFT base (5f39957f…) matched the registry. Node scripts `serve_lora.sh`, `p2_window.sh` and `window_close.sh` matched the repository. Jobs per model write complete files (resumable by model). |
| Plan | `scripts/gpu/plans/utrb_w1.plan` + `_jobs.txt`. The optional dev jobs were dropped: the registered calibrations already have N2-dev rows. |
| Window | 14:27:22 → 14:47:13 UTC (wall 1,181 s); watchdog 50 min (hard limit 60) |
| **Shared 7B downtime** | **1,177 s (19.6 min)**, SIGTERM → health 200 |
| Phase utrb_base (pinned base + LoRA) | SFT s43 and s44, GRPO s43 and s44, extended GRPO C300: joint + forced, 3,000 items each, 139–144 s per model (20.9–21.6 items/s, 2 requests per item). Original GRPO C150 forced only: 2,250 items, 99 s. |
| Phase utrb_d (merged SFT base + LoRA) | SFT → GRPO D050 and filtered GRPO D2050: joint + forced, 139 s each |
| Requests | **39,000** (7 × 6,000 + 2,250 = 44,250 HTTP requests including the forced pass) |
| GPU | Peak 21,955 MiB; maximum 77 °C. About **0.32 GPU-hours** of serving. |
| Failures | 0 skipped, 0 failed jobs |
| Restoration (`window_close.sh`) | The original launch line was relaunched. Health 200 after 35 s; `/v1/models` lists Qwen/Qwen2.5-7B-Instruct (max_model_len 4,096); test inference answered; GPU 20,205 MiB. |
| Independent verification (after the window) | Health 200; model listed; a chat completion replied "OK"; 20,207 MiB in use; the :8000 listener present. The PID is new (1257312) because the service was relaunched from its recorded original command. |

## 2. Qwen2.5-7B-Instruct on the shared service (no downtime)

| Item | Value |
|---|---|
| Access | SSH tunnel to the node's :8000 (the shared service itself) |
| Protocol | R_name, greedy, joint + forced (structured choice), 3,000 items (6,000 requests). A 10-item smoke test was run first. |
| Concurrency | **8 workers** (conservative; earlier PT-F4 runs used 16) |
| Wall time | 615.6 s (4.9 items/s) |
| Outcome | 0 skipped, 0 invalid forced outputs. The service stayed healthy (health 200 afterwards); the tunnel was closed. |

## 3. Kimi K3.1 (bedrock-runtime, least-privilege `research-user` profile; no root credentials)

| Item | Value |
|---|---|
| Integration | `bedrock-runtime` tool_routing runner (commit 428b1bc). New `utrb_v1` split = the N2 eval file (sha256 verified against `pt_n2.json`) restricted to the 2,840 UTRB-v1 manifest ids (`ids_manifest`, its sha256 recorded). The R_name prompt and parser are imported from this repository. |
| Unsupported decoding parameters | `temperature` and `top_p` are rejected by Kimi K3.1 on Bedrock and were not sent (`null` in the config). `max_tokens` is 4,096. Reasoning is internal and its tokens are counted as output. No constrained decoding, so **forced choice is unsupported**. |
| Smoke test | N2 dev, 7 items (7 / 7 successful), est. $0.03 |
| Main run | 2,840 / 2,840 successful; 0 API failures; 0 truncations; 0 invalid outputs; wall 1,656 s; concurrency 4; 120 requests per minute client limit |
| Tokens | Mean per request: 965.7 input (including cache-write tokens, which Bedrock bills separately) and 213.7 output (including reasoning) |
| Retries | 433 retried attempts, all throttling (client limit 120 / min); latency p50 / p95 / p99: 0.67 / 4.23 / 11.0 s successful attempt, 0.72 / 5.77 / 12.2 s end to end |
| **Estimated spend** | **$21.31 (main) + $0.03 (smoke) = $21.34 ≤ $25 cap.** These are Kimi **K3** standard list prices (K3.1 not listed): $3.30 / M input, $4.125 / M cache write, $16.50 / M output. **A proxy estimate, not billing.** |
| Reuse | The PT-R1 confirm and scale runs were not repeated |

## 4. Traditional baselines (CPU)

| Item | Value |
|---|---|
| Routers | random (uniform; NO_CALL prior), keyword, BM25 (P1-B registry IDF, k1 1.2, b 0.75), bge-m3 dense, supervised two-stage LR (lexical; lexical + bge-m3) |
| bge-m3 | Local weights downloaded anonymously from the public hub: revision 5617a9f61b028005a4858fdac845db406aefb181, the same revision as the cached tokenizer. The stored Hugging Face token had expired and was not used or modified. Dense CLS, L2-normalised cosine. 920 request embeddings in 18.4 s on CPU (float32, stored float16). They agree with the stored GPU embeddings at cosine ≥ 0.99999 on 40 re-embedded texts. |
| Supervised LR | Refit with the P1-C code on the Baseline train split. It reproduces the stored P1-C Baseline-confirm predictions **5,600 / 5,600** for both variants: the same frozen baseline, not new training. |
| Thresholds | NO_CALL threshold fitted on N2 dev only. BM25, keyword and both LRs select thresholds that never abstain (−∞ / 0). bge-m3: τ = 0.451. |
| Hybrid (P1-E4, D-070) | **Not evaluated:** its components (base 1.5B native + NO_CALL prompt, 7B P1-E routing prompt) do not exist on UTRB-v1, and producing them was outside the approved window. Recorded as MISSING, not substituted. |

## 5. Integrity

- **Validation:** all 36 prediction files behind the tables pass `utrb_validate.py` (ids, single model, registry alias, prompt condition, protocol, re-scored outcomes, forced picks are candidates). For Kimi, the manifest's dataset and ids-manifest sha256 values were also checked.
- **UTRB-v1 unchanged:** 568 requests / 2,840 items / 2,105 tool / 735 NO_CALL; source sha256 fcd48820…. Ambiguity flags are supplementary annotations in a separate file.
- **confirm2:** not touched.
