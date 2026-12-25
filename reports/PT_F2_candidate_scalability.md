# Paper 1 — PT-F2: candidate-set scalability (K = 5 to 100)

**Decision:** D-081.

**Status:** **measured** for the local routers (window F1, inference only; frozen 7B through the shared service).

**Kimi K3.1:**
- **Not run** with the Paper 1 interface: Bedrock blocked; see [PT_F1](PT_F1_frontier_paired_comparison.md).
- Its existing D-080 predictions use the Baseline **Tool-ID** prompt, so they are reported **descriptively only**.

**Data and figure:**
- data: `results/PT_F_comparison.json` (`F2`), audit `results/PT_F2_scale_audit.json`;
- figure: [`pt_f_scalability.svg`](figures/pt_f_scalability.svg).

## Benchmark and validity audit

**Benchmark:** the original Baseline P1-B **scale** track:
- 300 requests (210 tool, 90 NO_CALL), each shown with K = 5, 10, 20, 50 and 100 candidates, so 1,500 items;
- the **same requests at every K.**

**Audit against Paper 1 training data** (`pt_f2_scale_audit.py`):
- **No request-level overlap:** 0 exact, 0 source-row, 0 template and 0 near-duplicate (word-trigram Jaccard ≥ 0.6; P95 of the maximum Jaccard is 0.42) matches. **No new scale benchmark was needed.**
- **Tool overlap exists:** 105 / 210 gold tools are Paper 1 training tools, and 76–82% of the candidates are. The claim is therefore **"unseen requests over a mostly trained tool registry"**, not unseen tools. Results are split by whether the gold tool was trained (below).

**Interface:** the trained routers use the Paper 1 R_name prompt. The base 1.5B and 7B were evaluated with the same interface for a paired comparison. Multi-seed methods (SFT, GRPO) use 3 seeds, averaged per item.

## Results (joint accuracy, %)

| Method | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 | K = 5 → 100 drop [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-1.5B base | 76.7 | 68.0 | 63.0 | 54.3 | 50.7 | −26.0 [−32.3, −20.0] |
| **SFT** (3 seeds) | **86.6** | **84.7** | **81.0** | 74.7 | **71.9** | −14.7 [−18.8, −10.6] |
| GRPO (3 seeds) | 81.1 | 75.2 | 72.3 | 62.8 | 57.4 | −23.7 [−29.2, −17.9] |
| SFT + GRPO (seed 42) | 86.7 | 85.0 | 79.7 | **76.3** | 71.3 | −15.3 [−20.0, −10.7] |
| Frozen Qwen2.5-7B | 85.3 | 81.0 | 77.7 | 71.7 | 68.0 | −17.3 [−22.3, −12.3] |
| *Descriptive, Tool-ID prompt:* 7B (D-080) | 83.7 | 78.0 | 70.7 | 65.7 | 62.7 | −21.0 |
| *Descriptive, Tool-ID prompt:* **Kimi K3.1** (D-080) | *89.3* | *88.3* | *88.0* | *84.0* | ***82.7*** | ***−6.7*** [−10.3, −3.0] |

**NO_CALL accuracy and wrong-tool rate at K = 5 and K = 100:**

| Method | NO_CALL, K = 5 | NO_CALL, K = 100 | Wrong-tool rate, K = 5 | Wrong-tool rate, K = 100 |
|---|---:|---:|---:|---:|
| Base | 68.9 | 68.9 | 13.8 | 39.5 |
| SFT | 87.0 | 83.7 | 11.1 | 27.8 |
| GRPO | 77.0 | 73.7 | 12.4 | 36.8 |
| 7B | 87.8 | 77.8 | 11.4 | 31.4 |
| *Kimi (Tool-ID)* | *83.3* | *75.6* | *7.6* | *13.8* |

**Paired SFT − 7B** (same items and interface):

| K | Δ (pp) | 95% CI |
|---|---:|---|
| 5 | +1.2 | [−2.0, +4.7] |
| 20 | +3.3 | [−0.7, +7.4] |
| 100 | +3.9 | [−0.1, +8.1] |
| All K (clustered by request) | **+3.0** | [+0.6, +5.5] |

**GRPO − 7B, all K:** −7.0 [−9.8, −4.1].

**Trained vs untrained gold tools** (K = 100, tool items):

| Method | Gold tool trained (105) | Gold tool not trained (105) |
|---|---:|---:|
| SFT | 62.5 | 71.1 |
| 7B | 62.9 | 64.8 |
| Base | 34.3 | 51.4 |

SFT's scale advantage is not explained by trained tools.

**Position sensitivity** (scale tool items, gold first vs last, the other candidates in original order):

| Method | K = 20 first / last (gap) | K = 100 first / last (gap) |
|---|---|---|
| Base | 73.3 / 47.6 (**+25.7**) | 78.1 / 26.7 (**+51.4** [+44.3, +58.1]) |
| SFT s42 | 75.7 / 81.4 (−5.7) | 74.8 / 76.2 (−1.4 [−6.2, +3.3]) |
| GRPO s42 | 77.1 / 61.0 (+16.2) | 78.6 / 36.2 (**+42.4**) |
| SFT + GRPO | 76.2 / 81.0 (−4.8) | 74.3 / 75.7 (−1.4) |

**Prompt size and latency** (R_name prompts):
- **Mean input:** about 2,124 tokens per request at K = 100.
- **Local single-stream P50** (RTX 3090, vLLM, SFT adapter):

  | K | P50 |
  |---:|---:|
  | 5 | 89 ms |
  | 20 | 97 ms |
  | 50 | 138 ms |
  | 100 | 198 ms |

- **Batched throughput on the scale mix:** 22.8 req/s (SFT adapter) and 25.9 req/s (base).
- **7B and Kimi latency:** in [PT_F4](PT_F4_accuracy_latency_cost.md).

## Interpretation

1. **Registry size remains the main weakness of the small routers.** SFT loses 14.7 pp from K = 5 to K = 100 and reaches 71.9% at K = 100.
2. **SFT vs the frozen 7B:** SFT is at least as good as the 7B at every K (+3.0 pp overall, clustered CI excludes 0), with **no position bias**. The base and GRPO models collapse when the gold is listed last among 100 tools (−51 / −42 pp).
3. **Kimi K3.1 degrades far less** (−6.7 pp; 82.7% at K = 100) in the D-080 run.
   - **Limits of the comparison:** that run used the Tool-ID prompt, so SFT − Kimi is **not a paired same-interface comparison.**
   - **Still,** the gap at K = 100 (≈ 11 pp) is too large to attribute to the interface alone; the 7B's own Tool-ID → name difference is +5 pp.
   - **Implication:** for registries of 50–100 tools the small router needs help, e.g. retrieval to a shortlist. The Baseline found BM25 top-k → LLM effective. Training at larger K is untested.

## Matched-interface Kimi K3.1 run: registered protocol (D-083, before any request)

**Approval:** approved by the user with a **$15 hard cap**. Identity: `research-user` (least-privilege policy `ToolRoutingKimiK31Invoke`). Implementation: bedrock-runtime `benchmarks/tool_routing` (`config_paper1.yaml`, split `scale`).

**Items and interface:**
- **Items:** the 1,500 Baseline scale items (300 requests × K = 5, 10, 20, 50, 100; P1-B confirm sha256 `46803f49`, track `scale`). These are the same items as `data/processed/pt/f_scale.jsonl`, used for the local routers.
- **Interface:** **identical to the local routers**:
  - the Paper 1 R_name prompt (tool names as identifiers, descriptions truncated at 400 characters, original candidate order);
  - `parse_greedy` + `outcome`.

**Comparisons:**
- **Methods:** Kimi vs Base 1.5B, SFT (3 seeds, seed-averaged per item), GRPO (3 seeds), SFT → GRPO and the frozen 7B, all with matched predictions on these items.
- **Statistics:** paired differences with 95% CIs from a **cluster bootstrap by underlying request** (300 clusters), per K and for all K pooled.
- **Equivalence (pre-defined):** claimed only if the **90% clustered CI of the pooled difference lies within ±2 pp** (TOST, α = 0.05). Per-K differences are descriptive. A non-significant difference is not called equivalent.

**Position sensitivity:**
- **What it uses:** the gold-first / gold-last variants (`f_scale_position.jsonl`), run only with the budget left after the 1,500 items.
- **Order:** K = 20 (420 items) first, then K = 100 if the remaining cap allows. Anything not run is reported as not run.

**Preserved separately:** the earlier, unmatched Kimi scale numbers (D-080 run, Tool-ID prompt) stay in the tables as "descriptive, Tool-ID prompt".

**Cost estimate:** $10.60 (dry run with the Paper 1 prompts; the measured Tool-ID-prompt run on these items cost $11.12).

## Matched-interface Kimi K3.1 results (measured, D-083)

**Runs** (bedrock-runtime, `research-user`, identical R_name prompt / candidates / order / parser as the local routers):

| Run | Items | Successful | Truncated | Throttled attempts (recovered) | Cost |
|---|---:|---:|---:|---:|---:|
| `20261225T180404Z-f9e597` (scale) | 1,500 | 1,500 | 0 | 162 | **$9.59** |
| `20261225T181745Z-45e2d8` (position, K = 20 half) | 420 | 420 | — | — | **$1.91** |
| **Total of the $15 cap** | | | | | **$11.51** |

**Not run:** the K = 100 position variants (estimated $5.12) would have exceeded the cap and were not run, as registered.

**Accuracy by K** (same 300 requests; SFT and GRPO = 3-seed means):

| Method | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 | Drop K = 5 → 100 |
|---|---:|---:|---:|---:|---:|---|
| **Kimi K3.1 (matched)** | **89.7** | **89.0** | **87.7** | **83.3** | **82.3** | −7.3 [−11.0, −3.7] |
| SFT | 86.6 | 84.7 | 81.0 | 74.7 | 71.9 | −14.7 [−18.8, −10.6] |
| SFT + GRPO | 86.7 | 85.0 | 79.7 | 76.3 | 71.3 | −15.3 |
| Frozen 7B | 85.3 | 81.0 | 77.7 | 71.7 | 68.0 | −17.3 |
| GRPO | 81.1 | 75.2 | 72.3 | 62.8 | 57.4 | −23.7 |
| Base | 76.7 | 68.0 | 63.0 | 54.3 | 50.7 | −26.0 |
| *Kimi, Tool-ID prompt (D-080; preserved, unmatched)* | *89.3* | *88.3* | *88.0* | *84.0* | *82.7* | *−6.7* |

**NO_CALL accuracy / wrong-tool rate by K:**

| Method | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 |
|---|---|---|---|---|---|
| Kimi | 83.3 / 7.6 | 82.2 / 7.6 | 82.2 / 10.0 | 75.6 / 12.9 | 75.6 / **14.3** |
| SFT | **87.0** / 11.1 | **87.0** / 14.0 | **86.7** / 17.9 | **80.4** / 24.6 | **83.7** / 27.8 |
| 7B | 87.8 / 11.4 | 88.9 / 16.2 | 86.7 / 21.0 | 83.3 / 27.6 | 77.8 / 31.4 |

**Paired SFT − Kimi** (pp; 95% CI, cluster bootstrap by request):

| K | Δ (pp) | 95% CI |
|---|---:|---|
| 5 | −3.1 | [−6.3, +0.2] |
| 20 | −6.7 | [−10.8, −2.6] |
| 100 | **−10.4** | [−15.4, −5.7] |
| **All K** | **−6.6** | [−9.7, −3.6] (90% CI [−9.2, −4.0]) |

- **Not equivalent** within the pre-defined ±2 pp margin; **Kimi is better.**
- **Other methods vs Kimi, all K:** SFT + GRPO −6.6; 7B −9.7; GRPO −16.6; Base −23.9. All CIs exclude 0.

**Position sensitivity** (gold first vs last, other candidates in original order):

| Method | K = 20 gap | K = 100 gap |
|---|---|---|
| Kimi | +4.8 [+1.9, +7.6] (92.4 / 87.6) | not run (budget) |
| SFT | −5.7 [−10.5, −1.0] | −1.4 [−6.2, +3.3] |
| Base | +25.7 | +51.4 |
| GRPO | +16.2 | +42.4 |

**Kimi efficiency by K** (measured, concurrency 4):

| K | Mean prompt tokens | Mean output tokens | P50 latency | P95 latency (total) | Cost per 1,000 decisions |
|---:|---:|---:|---:|---:|---:|
| 5 | 323 | 106 | 596 ms | 1,259 (2,760) ms | $3.07 |
| 10 | 425 | 124 | 613 ms | 1,595 (3,189) ms | $3.79 |
| 20 | 626 | 145 | 635 ms | 2,056 (3,217) ms | $4.97 |
| 50 | 1,224 | 176 | 675 ms | 2,998 (3,686) ms | $7.95 |
| 100 | 2,224 | 183 | 768 ms | 2,689 (3,763) ms | **$12.19** |

**Local SFT, for comparison** (single stream, RTX 3090): P50 89 / 106 / 97 / 138 / 198 ms at K = 5 / 10 / 20 / 50 / 100, with about 2,124 prompt tokens at K = 100.

**Interpretation (matched):**
- **The gap grows with registry size:** the frontier model's advantage over the specialised router grows from about 3 pp (K = 5, n.s.) to about 10 pp (K = 100).
- **The cause is tool selection:** Kimi's wrong-tool rate at K = 100 is 14% vs 28% for SFT. SFT keeps the better NO_CALL accuracy at every K.
- **Interface:** matching it changed Kimi's numbers by less than 1 pp, so the earlier unmatched comparison was not an interface artefact.
- **Implication:** large registries are the main remaining weakness of the specialised router.
