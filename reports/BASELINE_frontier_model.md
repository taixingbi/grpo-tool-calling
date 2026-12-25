# Baseline — Frontier-model routing baseline (Kimi K3.1 on Amazon Bedrock)

**Decision record:** D-080.

**Status:** §1–§3 are frozen before the full benchmark run. §4 onward holds the measured results.

**Classification:** an **additional descriptive baseline comparison** on the already-inspected P1-B confirm benchmark. It is **not** a new independent confirmation.

## 1. Repository verification (canonical Bedrock repository)

| Check | Result |
|---|---|
| GitHub API (unauthenticated) for `taixingbi/bedrock-runtime` and `taixingbi/benchmark-bedrock` | both "Not Found": private repositories; repository IDs not readable without authentication |
| `git ls-remote` on both URLs | **not completed:** the git credential helper (macOS keychain) did not answer during this session (see the Progress note) |
| Local checkouts | exactly one: `model-serving/bedrock-runtime`, `origin = https://github.com/taixingbi/bedrock-runtime.git`, branch `main`; HEAD `530f253` before this work |
| No `benchmark-bedrock` checkout | none exists locally; nothing was cloned or duplicated |

**Conclusion:**
- `bedrock-runtime` is the canonical repository; it holds the runtime and the existing quality and performance benchmarks.
- The user's observation of a shared repository ID is consistent with `benchmark-bedrock` having been renamed.
- No remote was changed, because the local remote already uses the canonical name.

**Reused components:**
- `bedrock_runtime/converse()`: Converse API, typed errors, retries with jittered backoff, usage, latency;
- `benchmarks/common.py`: fsynced JSONL, run ids, percentiles;
- the offline-test pattern with a fake client.

**New module:** `benchmarks/tool_routing/` (commit `7229a22`). The existing MMLU-Pro / GPQA Diamond / IFEval quality and performance benchmarks are unchanged; their tests pass (89 tests total).

**Runtime change:** `converse()` now also records `cacheReadInputTokens` / `cacheWriteInputTokens`. Bedrock applies automatic prompt caching to this model and reports cache tokens **outside** `inputTokens`; without the fix, input usage was undercounted about 15–20×.

## 2. Model selection (frozen before any confirm-split request)

**Candidates checked in us-east-1** (Bedrock `ListFoundationModels`, `ListInferenceProfiles`, one trivial "Reply with exactly: OK" call each; no benchmark item was used):

| Model | Listed | Invocation |
|---|---|---|
| **Moonshot AI Kimi K3.1** (`moonshotai.kimi-k3.1`, profile `us.moonshotai.kimi-k3.1`) | ACTIVE, inference profile | **OK**: 0.53 s, reasoning content returned; `temperature` and `topP` rejected (ValidationException) |
| Anthropic Claude Fable 5.2 (`us.anthropic.claude-fable-5-2`) | ACTIVE | **AccessDenied** ("not available for this account") |
| Anthropic Claude Opus 5.6 (`us.anthropic.claude-opus-5-6`) | ACTIVE | **AccessDenied** |

**Selected: Kimi K3.1.**
- **Why:** it is the user's preferred candidate, the newest Moonshot model on Bedrock (K3.1 > K3 > K2.5), and among the strongest general-purpose models this account can invoke.
- **Not usable:** the stronger-or-comparable Anthropic models are not accessible to this account.
- **Choice made before any benchmark result** and not revisited.
- **One model only:** only one frontier model is benchmarked; no model was compared to pick the most accurate.

**Not verified here:** the provider's published capability claims (tool use, instruction following). No other frontier model was evaluated.

**Quota:** cross-Region inference, 1,000,000 tokens per minute, adjustable (Service Quotas `L-B37A8021`).

**Price** (AWS Price List API, 2026-12-25):
- **K3.1 is not listed.** Planning and reporting use **Kimi K3 on-demand standard, us-east-1**.
- **Per million tokens:** input $3.30, cache write (30 min) $4.125, cache read $0.33, output $16.50.
- **Reported costs are estimates at that price, not invoice amounts.**

## 3. Frozen evaluation configuration

| Item | Value |
|---|---|
| Benchmark | P1-B confirm, `data/processed/paper1/bench/confirm.jsonl`, sha256 `46803f49…`, 5,600 items: seen 1,000 / unseen tools 1,000 / hard 600 / unseen families 1,500 (core 4,100) + scale 1,500 (K = 5, 10, 20, 50, 100; 300 each) |
| Prompt | the original zero-shot routing prompt, `routing/llm.py` `messages(ex, "zero")` (system prompt + "Available tools: - Tool ID: name - description … Answer with one Tool ID from the list or NO_CALL."), imported, not copied; the frozen 7B / 1.5B zero-shot rows used the same prompt |
| Scorer | `routing/core.py` `parse_output` / `outcome`: strict, unchanged; invalid outputs and API failures count as wrong (end-to-end) |
| Model call | Converse, `us.moonshotai.kimi-k3.1`, us-east-1, `maxTokens` 4,096, no temperature / topP (rejected by the model), default reasoning, no tools / tool config |
| Execution | concurrency 4, 120 requests / min, up to 6 attempts (backoff 2–60 s with jitter), read timeout 300 s |
| Budget | **hard cap $60.** Estimate from the dev smoke test: about $25–30 |
| Code / config sha256 | `config.yaml` `c49fcafe…`, `runner.py` `c27a824c…`, `dataset.py` `2856e1f7…`, `report.py` `df4713a6…`, `bedrock_runtime/client.py` `6c72babd…` (bedrock-runtime commit `7229a22`) |

**Preflight:**
- **AWS authentication:** the default credential chain (the root user of the personal research account, which the bedrock-runtime README advises against).
- **Invocation access:** verified.
- **Offline tests:** 89 passed.
- **Dry run:** passed; checksums verified.
- **Smoke tests:** two runs on 40 track-stratified **dev** items (not confirm), 40 / 40 successful, P50 611–696 ms, about $0.002 per request.
  - **Non-determinism:** the same 40 items scored 92.5% and 95.0% in the two runs.
  - **Cost accounting:** the first run's cost undercounted cache tokens; this was fixed before freezing.

## 4. Results (measured; run `20261225T132948Z-c2a4db`)

**Data:**
- [`results/BASELINE_frontier_comparison.json`](../results/BASELINE_frontier_comparison.json) (aggregates; `baseline_frontier.py`);
- bedrock-runtime `results/tool_routing/20261225T132948Z-c2a4db/summary.json`.

**Run:**
- 5,600 / 5,600 logical requests succeeded; no API failure; no truncation (all `end_turn`); invalid outputs 0.
- End-to-end and conditional accuracy are therefore identical.

### 4.1 Comparison table (P1-B confirm; joint accuracy; same items, prompt and scorer)

| Router | Core 4,100 [95% CI] | All 5,600 | Seen | Unseen tools | Unseen families | Hard | Core NO_CALL items (1,148) | K = 100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random (uniform) | 17.4 | 14.5 | 10.9 | 9.2 | 30.1 | 10.0 | 22.0 | 1.0 |
| BM25 | 77.5 [76.2, 78.7] | 75.4 | 89.1 | 90.3 | 64.1 | 70.2 | 79.2 | 61.3 |
| BGE-M3 embedding | 71.9 | 68.2 | 78.8 | 83.4 | 60.0 | 71.2 | 66.2 | 49.0 |
| Qwen2.5-1.5B zero-shot (routing prompt) | 67.6 | 61.9 | 74.1 | 75.1 | 60.1 | 63.0 | 43.1 | 33.3 |
| Qwen2.5-1.5B native tool format | 76.4 [75.1, 77.7] | 71.0 | 76.3 | 79.4 | 73.9 | 77.8 | 44.1 | 44.3 |
| Qwen2.5-7B zero-shot (routing prompt) | 83.4 [82.2, 84.5] | 80.4 | 91.1 | 91.2 | 75.8 | 76.5 | 84.8 | 62.7 |
| **Kimi K3.1 zero-shot (Bedrock)** | **93.8** [93.1, 94.5] | **91.9** | **97.5** | **98.9** | **89.7** | **89.5** | **85.2** [83.0, 87.1] | **82.7** [78.0, 86.5] |

**Every earlier row reproduces `results/P1_routing_comparison.json` exactly** (recomputed from the stored per-item outputs).

**Kimi error breakdown, core 4,100:**

| Measure | Value |
|---|---:|
| Correct-tool accuracy | 97.2% |
| Unnecessary calls (NO_CALL items) | 14.8% |
| Missed calls | 0.3% |
| Wrong tool | 2.5% |
| Invalid outputs | 0 |

### 4.2 Paired differences (Kimi − router, pp; cluster bootstrap by request, exact McNemar)

| Subset | vs Qwen2.5-7B | vs BM25 | vs Qwen2.5-1.5B native |
|---|---|---|---|
| Core 4,100 | **+10.4** [+9.3, +11.5] | +16.4 [+15.1, +17.7] | +17.4 [+16.2, +18.7] |
| Hard (600) | +13.0 [+9.8, +16.3] | +19.3 [+15.8, +22.8] | +11.7 [+8.7, +15.0] |
| Unseen families (1,500) | +13.9 [+11.7, +16.2] | +25.7 [+23.0, +28.3] | +15.8 [+13.4, +18.1] |
| **Core NO_CALL items (1,148)** | **+0.4 [−1.6, +2.4], p = 0.73 (no difference)** | +6.0 [+3.4, +8.6] | +41.1 [+37.7, +44.5] |
| Scale, all K (1,500; 300 requests × 5 K) | +14.3 [+10.7, +17.9] | +16.7 [+12.5, +21.1] | +30.3 [+25.8, +35.0] |
| K = 100 (300) | +20.0 [+14.3, +25.3] | +21.3 [+15.7, +27.0] | +38.3 [+32.3, +44.3] |

### 4.3 NO_CALL, unseen families, candidate-set size

**NO_CALL by label provenance** (core):

| Provenance | Kimi | 7B |
|---|---:|---:|
| Dataset irrelevance (644) | **82.0** | 86.7 |
| Checked gold removal (250) | 96.0 | 97.6 |
| Gold removed by the dataset (When2Call / BFCL, 224) | 80.4 | 67.4 |
| Environment no-tool (30) | 100 | 66.7 |

**Unseen families by source:**

| Source | Kimi |
|---|---:|
| BFCL | 85.6 |
| When2Call | 90.1 |
| Environment | 98.3 |

**Scale (the same 300 requests at each K):**

| K | Kimi | 7B | BM25 |
|---:|---:|---:|---:|
| 5 | 89.3 | 83.7 | 78.3 |
| 10 | 88.3 | 78.0 | 73.3 |
| 20 | 88.0 | 70.7 | 70.7 |
| 50 | 84.0 | 65.7 | 65.0 |
| 100 | 82.7 | 62.7 | 61.3 |

Kimi loses 6.7 pp from K = 5 to K = 100; the 7B loses 21.0 pp.

### 4.4 Remaining failure modes (Kimi, all 5,600; 456 errors)

| Failure mode | Count |
|---|---:|
| Scale: wrong tool among many candidates | 108 |
| Unseen families: unnecessary call on a dataset-irrelevance item | 94 |
| Scale: unnecessary call on a dataset-irrelevance item | 91 |
| Hard: wrong tool (lexical competitor chosen) | 60 |
| Unseen families: unnecessary call on a dataset gold-removed item | 44 |
| Seen: unnecessary call | 21 |
| Missed calls (all tracks) | 12 |
| Other | 26 |

- **Over-calling dominates the non-scale errors:** 261 unnecessary calls vs 12 missed calls.
- **Shared errors:** 170 of Kimi's 253 core errors are also errors of the 7B, and 153 are also errors of BM25.
- **Interpretation:** this concentration on the same items, and on **dataset-supplied irrelevance labels that no human has verified**, means part of the NO_CALL "error" may be label ambiguity. It is not resolved here.

### 4.5 Reliability and efficiency (measured configuration: us-east-1, concurrency 4, 120 requests / min client limit)

| Metric | Value |
|---|---|
| API success | 100% (5,600 / 5,600) |
| Throttled attempts | 780 of 6,380 attempts (12%), all recovered by retry; 0 timeouts; 0 truncations |
| Latency, successful attempt: P50 / P95 / P99 | 599 / 1,546 / 4,603 ms |
| Latency, total including retries: P50 / P95 / P99 | **620 / 3,077 / 7,259 ms** |
| Tokens | 3.58 M prompt (3.42 M billed as cache writes: automatic caching, no cache reads), 0.63 M output incl. reasoning (mean 113 per request; median reasoning 219 characters) |
| **Cost** (Kimi K3 standard price; K3.1 unlisted) | **$25.10 total, $4.48 per 1,000 routing decisions** |
| Throughput | 1.94 successful requests / s (bounded by the client rate limit, not by Bedrock) |
| Budget | cap $60; 42% used |

**Illustrative local references** (different measurement configurations, **not a paired comparison**):

| Router | P50 single-stream latency | Marginal API cost |
|---|---:|---|
| Baseline frozen Qwen2.5-7B, vLLM, RTX 3090 | 226 ms | none (owned GPU) |
| Baseline frozen Qwen2.5-1.5B | 84 ms | none |
| Paper 1 SFT LoRA 1.5B | 85 ms | none |

## 5. Limitations of this comparison

- **Not a fresh confirmation:** P1-B confirm was inspected before. This is an additional descriptive comparison; there is no gate.
- **Not deterministic:** Kimi K3.1 rejects temperature / top_p. Repeated runs can differ (dev smoke: 92.5% vs 95.0% on the same 40 items), and one run was made.
- **Unverified labels:** hard-distractor and NO_CALL labels are rule-derived or dataset-supplied; part of the NO_CALL errors may be label noise.
- **Estimated cost:** the price is Kimi K3's; K3.1 is not in the Price List. It is not an invoice amount.
- **One frontier model:** stronger models (Anthropic) were not accessible. The result is "this strong frontier model", not "frontier LLMs" in general.
- **Different dataset from Paper 1:** the Paper 1 trained models were not evaluated on P1-B, and the frontier model was not evaluated on the Paper 1 split, so **no paired comparison with the trained routers exists**.
- **Latency:** measured from one client through a cross-Region inference profile under a 120 / min limit. It is not comparable to local single-stream numbers.
