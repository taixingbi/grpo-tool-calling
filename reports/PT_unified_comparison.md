# Paper 1 — Unified comparison on UTRB-v1

**Decision:** D-093.

**Status:**
- **Benchmark:** a development-era benchmark that has already been inspected; not confirmatory.
- **Seeds:** one per row.
- **Data:** `results/UTRB_comparison.json`, produced by `utrb_compare.py`.
- **Tables:** `paper1-post-training/benchmark/tables/`.

**Inclusion rules:**
- Every row has COMPLETE predictions on the identical 2,840 items, with the same prompt, candidates, order, decoding and scoring.
- Missing models are absent, not imputed: the 7B, Kimi, the SFT / GRPO seeds 43 / 44, SFT → GRPO, filtered GRPO and extended GRPO ([coverage](PT_unified_prediction_coverage.md)).
- Calibrated and combined methods are derived from component predictions, with thresholds fitted on N2 dev only.
- BM25 and keyword were run on CPU in this phase.

UTRB-v1 (Paper 1 Unified Tool Routing Benchmark, development-era primary). 2840 items, 568 requests x K = 5, 10, 20, 50, 100. Single seed for every row. Every cell: identical items, R_name prompt, greedy decoding; a model appears only with COMPLETE predictions. Missing models are listed in PT_unified_prediction_coverage.md, never filled.

Denominators: overall = 2840, no_call = 735, correct_tool = 2105, k50 = 568, k100 = 568, high_density = 456, unseen_tools = 645, held_out_families = 710.

| Method | Overall | NO_CALL | Correct tool | Forced choice | K=50 | K=100 | High density | Unseen tools | Held-out families | Overall vs original SFT [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BM25 lexical routing | 48.1 | 0.0 | 64.8 | 64.8 | 48.1 | 48.1 | 54.0 | 77.5 | 57.0 | -15.8 [-18.9, -12.5] |
| Keyword overlap routing (P1-B) | 42.2 | 0.0 | 56.9 | 56.9 | 40.0 | 40.1 | 46.9 | 63.4 | 53.0 | -21.6 [-24.6, -18.6] |
| Qwen2.5-1.5B-Instruct (base) | 50.4 | 14.0 | 63.0 | 65.9 | 44.9 | 37.7 | 48.0 | 73.2 | 57.5 | -13.5 [-15.6, -11.4] |
| Original SFT (seed 42) | 63.8 | 13.1 | 81.6 | 82.4 | 57.6 | 57.0 | 69.7 | 90.8 | 75.5 † | reference |
| Original GRPO from base (C, step 150) | 54.0 | 10.5 | 69.2 | — | 48.2 | 42.6 | 53.7 | 79.5 | 62.2 † | -9.9 [-11.5, -8.2] |
| Matched-control SFT (N3) | 60.4 | 19.6 | 74.6 | 78.2 | 53.5 | 52.1 | 57.9 | 85.0 | 67.9 | -3.5 [-4.9, -1.9] |
| Hard-negative SFT (N3) | 71.6 | 73.5 | 70.9 | 81.7 | 65.8 | 60.7 | 60.1 | 80.0 | 61.0 | +7.8 [+4.4, +11.1] |
| Hard-negative SFT, merged (GRPO start) | 71.2 | 72.8 | 70.6 | 81.8 | 64.8 | 60.4 | 59.4 | 79.7 | 60.6 | +7.3 [+4.0, +10.7] |
| Curriculum SFT (N3) | 56.3 | 3.7 | 74.7 | 76.9 | 53.0 | 47.2 | 63.4 | 83.4 | 66.6 | -7.5 [-9.2, -5.8] |
| Uniform GRPO (N4, step 25) | 72.2 | 64.9 | 74.7 | 82.0 | 64.3 | 60.7 | 64.2 | 83.3 | 65.2 | +8.3 [+5.3, +11.3] |
| Dynamic-sampling GRPO (N4, step 50) | 72.0 | 68.0 | 73.4 | 82.3 | 64.6 | 61.3 | 63.6 | 82.0 | 64.1 | +8.2 [+5.0, +11.3] |
| Label-anchoring GRPO (N4, step 25) | 72.2 | 64.8 | 74.7 | 82.0 | 64.6 | 61.8 | 65.1 | 83.3 | 65.3 | +8.3 [+5.3, +11.3] |
| Calibrated original SFT (dev threshold on S1) | 64.2 | 28.4 | 76.7 | 82.4 | 58.1 | 56.0 | 64.9 | 85.0 | 70.8 † | +0.3 [-1.2, +1.9] |
| Calibrated hard-negative SFT (dev threshold on S1) | 71.9 | 71.2 | 72.2 | 81.7 | 65.5 | 60.9 | 62.5 | 81.2 | 61.4 | +8.1 [+4.7, +11.4] |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 72.0 | 71.2 | 72.3 | 82.0 | 65.7 | 61.1 | 62.9 | 81.1 | 61.4 | +8.2 [+4.8, +11.4] |
| Combined router: S-HN detector + original-SFT chooser | 71.7 | 71.2 | 71.9 | 82.4 | 64.6 | 61.8 | 60.5 | 81.5 | 60.7 † | +7.8 [+4.7, +11.0] |

† the model's training data contains the held-out-family tools (PT-era training): not a held-out measurement.
Correct tool, high density, unseen tools and held-out families are joint-routing correct-tool rates on tool items (a missed call counts as wrong). Forced choice = constrained choice among the candidates (no NO_CALL), tool items. BM25 / keyword forced choice = argmax score; their dev-tuned NO_CALL threshold never abstains on these sets.

## Error rates, call decision, latency

| Method | Unnecessary call | Missed call | Wrong tool | Invalid | Call precision | Call recall | Call AUROC (S1) | High density, forced | Forced vs original SFT [95% CI] | Latency p50 / p95 / p99 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| BM25 lexical routing | 100.0 | 0.0 | 35.1 | 0.0 | 74.1 | 100.0 | — | 54.0 | -17.5 [-21.7, -13.5] | — |
| Keyword overlap routing (P1-B) | 100.0 | 0.0 | 43.1 | 0.0 | 74.1 | 100.0 | — | 46.9 | -25.5 [-29.6, -21.5] | — |
| Qwen2.5-1.5B-Instruct (base) | 73.6 | 5.6 | 28.2 | 5.6 | 78.0 | 91.2 | 0.590 | 48.9 | -16.5 [-18.7, -14.2] | 1.817 / 2.322 / 2.977 |
| Original SFT (seed 42) | 86.8 | 1.9 | 16.0 | 0.5 | 76.3 | 97.6 | 0.650 | 70.4 | reference | 2.05 / 2.504 / 2.81 |
| Original GRPO from base (C, step 150) | 82.3 | 2.5 | 25.8 | 3.7 | 76.8 | 95.0 | 0.630 | — | — | 2.049 / 2.604 / 3.042 |
| Matched-control SFT (N3) | 80.0 | 11.3 | 13.3 | 0.6 | 75.9 | 87.9 | 0.600 | 64.2 | -4.2 [-5.6, -2.9] | 2.069 / 2.519 / 2.735 |
| Hard-negative SFT (N3) | 26.4 | 18.7 | 10.0 | 0.3 | 89.8 | 81.0 | 0.870 | 71.5 | -0.7 [-2.2, +0.8] | 2.042 / 2.482 / 2.709 |
| Hard-negative SFT, merged (GRPO start) | 27.1 | 19.2 | 9.8 | 0.3 | 89.5 | 80.4 | 0.860 | 71.3 | -0.6 [-2.1, +0.9] | 1.827 / 2.201 / 2.44 |
| Curriculum SFT (N3) | 95.2 | 2.6 | 21.9 | 0.9 | 74.4 | 96.6 | 0.450 | 65.6 | -5.5 [-7.1, -3.8] | 2.08 / 2.557 / 2.816 |
| Uniform GRPO (N4, step 25) | 35.0 | 13.2 | 11.6 | 0.4 | 87.6 | 86.3 | 0.860 | 72.4 | -0.4 [-1.9, +1.1] | 2.082 / 2.503 / 2.733 |
| Dynamic-sampling GRPO (N4, step 50) | 31.8 | 15.3 | 10.8 | 0.3 | 88.3 | 84.3 | 0.860 | 72.6 | -0.1 [-1.6, +1.5] | 2.06 / 2.501 / 2.726 |
| Label-anchoring GRPO (N4, step 25) | 35.1 | 12.9 | 11.7 | 0.5 | 87.6 | 86.5 | 0.860 | 71.9 | -0.4 [-1.9, +1.1] | 2.078 / 2.531 / 2.8 |
| Calibrated original SFT (dev threshold on S1) | 71.6 | 11.1 | 12.2 | 0.0 | 78.1 | 88.9 | — | 70.4 | +0.0 [+0.0, +0.0] | — |
| Calibrated hard-negative SFT (dev threshold on S1) | 28.8 | 15.5 | 12.3 | 0.0 | 89.3 | 84.5 | — | 71.5 | -0.7 [-2.2, +0.8] | — |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 28.8 | 15.5 | 12.2 | 0.0 | 89.3 | 84.5 | — | 71.9 | -0.4 [-1.9, +1.1] | — |
| Combined router: S-HN detector + original-SFT chooser | 28.8 | 15.5 | 12.6 | 0.0 | 89.3 | 84.5 | — | 70.4 | +0.0 [+0.0, +0.0] | — |

Latency: per-request wall time inside the window that produced the row (48 concurrent client workers, shared GPU); comparable only within one window, not a deployment benchmark. Throughput: see PT_unified_comparison.md.


## Throughput, cost and training (from the producing runs; not one common hardware benchmark)

| Method | Throughput (as measured) | Training GPU-hours | Seeds |
|---|---|---|---|
| BM25 / keyword (CPU) | 0.07 / 0.06 ms per item (P1-B) | 0 | — |
| 1.5B models via vLLM on 1 × RTX 3090 (LoRA served) | about 25 requests/s at 48 workers inside a window (N7-B) | Original SFT 0.35; GRPO C150 0.61; N3 SFT 0.30–0.40; N4 GRPO 0.40 (S-HN) + 0.5 each | 1 in this table (3 exist for original SFT / GRPO: missing on UTRB-v1) |
| 7B (shared service) | 17.6 requests/s at 16 workers (PT-F4) | 0 | — |
| Kimi K3.1 (Bedrock) | 1.9 requests/s at concurrency 4 (scale run) | — | — |

**Inference cost assumptions:**
- Kimi: about $0.0064 per item at this benchmark's K mix (estimated list price; see the inference plan).
- Local models: GPU time only (no cloud cost); PT-F4 gives the per-request cost model.

## What the identical-item table shows (single seed; development-era)

**1. Tool discrimination is flat across post-training recipes.**
- Forced choice is original SFT 82.4, hard-negative SFT 81.7, GRPO arms 82.0–82.3.
- The paired differences vs original SFT are all within ±0.7 pp, with CIs spanning 0.
- The control and curriculum SFT are lower: −4.2 and −5.5 pp.
- The base model is −16.5 pp; BM25 is −17.5 pp.

**2. Joint-routing differences are call-decision differences.**
- Hard-negative SFT and its GRPO arms gain +7.3 to +8.3 pp overall over original SFT, entirely through NO_CALL (13.1 → 64.8–73.5). Correct tool falls (81.6 → 70.6–74.7).
- Call AUROC is 0.86–0.87 vs 0.65.
- Calibrating original SFT on dev adds only +0.3 [−1.2, +1.9]. Its call score cannot separate the classes.

**3. Combined routers add nothing.** The best is +8.2 pp overall vs original SFT, the same as calibrated S-HN (+8.1). This reproduces N7-B on the cleaned item set.

**4. Large K and density are where accuracy is lost.**
- K = 100 overall is 47–62 for the trained arms.
- High-density correct-tool rates are 58–70 (forced choice 64–73), against 81–83 forced overall.

**5. The held-out-family column is valid only for N2-trained arms.** Original SFT's 75.5 is marked † because its training contains those tools.

## Legacy identical-item tables (separate populations; never ranked against UTRB-v1)

## pt_confirm_r1

| Method | n | Joint | NO_CALL | Correct tool |
|---|---:|---:|---:|---:|
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 1688 | 96.0 | 92.6 | 97.2 | 
| Original SFT (seed 42) | 1688 | 94.3 | 96.4 | 93.6 | 
| Filtered GRPO (D2, step 50) | 1688 | 94.0 | 96.6 | 93.0 | 
| SFT -> GRPO (D, step 50) | 1688 | 93.9 | 96.6 | 92.9 | 
| Original SFT seed 43 | 1688 | 93.7 | 95.7 | 92.9 | 
| Original SFT seed 44 | 1688 | 93.0 | 96.2 | 91.8 | 
| Extended GRPO (C, step 300) | 1688 | 90.3 | 93.2 | 89.2 | 
| Qwen2.5-7B-Instruct (shared service) | 1688 | 90.2 | 95.5 | 88.3 | 
| Original GRPO seed 43 (step 150) | 1688 | 89.6 | 91.4 | 89.0 | 
| Original GRPO from base (C, step 150) | 1688 | 89.3 | 91.0 | 88.8 | 
| Original GRPO seed 44 (step 150) | 1688 | 87.9 | 93.2 | 85.9 | 
| Qwen2.5-1.5B-Instruct (base) | 1688 | 84.2 | 82.9 | 84.7 | 

## pt_f_scale

| Method | n | Joint | NO_CALL | Correct tool | K=5 | K=10 | K=20 | K=50 | K=100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 1500 | 86.4 | 79.8 | 89.2 | 89.7 | 89.0 | 87.7 | 83.3 | 82.3 |
| Original SFT seed 44 | 1500 | 80.4 | 85.8 | 78.1 | 87.7 | 84.7 | 82.3 | 75.7 | 71.7 |
| SFT -> GRPO (D, step 50) | 1500 | 79.8 | 86.0 | 77.1 | 86.7 | 85.0 | 79.7 | 76.3 | 71.3 |
| Original SFT (seed 42) | 1500 | 79.7 | 84.4 | 77.6 | 86.0 | 84.3 | 80.7 | 75.7 | 71.7 |
| Original SFT seed 43 | 1500 | 79.2 | 84.7 | 76.9 | 86.0 | 85.0 | 80.0 | 72.7 | 72.3 |
| Qwen2.5-7B-Instruct (shared service) | 1500 | 76.7 | 84.9 | 73.2 | 85.3 | 81.0 | 77.7 | 71.7 | 68.0 |
| Original GRPO seed 44 (step 150) | 1500 | 70.2 | 74.9 | 68.2 | 81.3 | 76.0 | 71.7 | 63.3 | 58.7 |
| Original GRPO seed 43 (step 150) | 1500 | 70.1 | 72.0 | 69.3 | 81.3 | 75.0 | 73.0 | 63.0 | 58.3 |
| Original GRPO from base (C, step 150) | 1500 | 69.0 | 68.7 | 69.1 | 80.7 | 74.7 | 72.3 | 62.0 | 55.3 |
| Qwen2.5-1.5B-Instruct (base) | 1500 | 62.5 | 60.7 | 63.3 | 76.7 | 68.0 | 63.0 | 54.3 | 50.7 |


**Legacy notes:**
- **Kimi on the same items:**
  - On PT-R1 confirm, Kimi leads overall (96.0 vs 94.3 for original SFT) because of its correct-tool rate (97.2 vs 93.6), while trailing on NO_CALL (92.6 vs 96.4).
  - On the scale set, Kimi's lead grows with K: at K = 100, 82.3 vs 71.7.
  - These are the only Kimi comparisons available today. Kimi has no UTRB-v1 predictions.
- **Contamination:** these benchmarks have 42–51 near-duplicate requests against PT SFT training under the stricter UTRB rules ([contamination audit](PT_unified_contamination_audit.md)). They are reported as published, with that caveat.

## Directly comparable today vs missing

| | |
|---|---|
| Directly comparable on UTRB-v1 (joint + forced) | base 1.5B; original SFT; control / hard-negative / curriculum SFT; S-HN merged; uniform / dynamic / anchoring GRPO; calibrated original and hard-negative SFT; two combined routers; BM25; keyword |
| Joint only | original GRPO (forced missing) |
| Missing (inference needed) | 7B; SFT seeds 43 / 44; GRPO seeds 43 / 44; SFT → GRPO; filtered GRPO; extended GRPO; Kimi (joint only possible); bge-m3; supervised LR; P1-E hybrid |
| Not trained | N9 E1, E1w, E2, E3 |
