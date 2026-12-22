# P1: Baseline evaluation of Qwen2.5-1.5B-Instruct on BFCL v4 (single-turn)

**Headline:** the base model scores **70.3% official BFCL AST accuracy on the frozen holdout** (n = 3,175; 95% CI [68.7, 71.9]), with its native chat template and greedy decoding.

| Key result | Value |
|---|---|
| Accuracy over the 10 categories (macro) | 72.2% |
| JSON validity of tool-call blocks | 99.6% |
| Lenient-parse accuracy | 70.3% (formatting is **not** the bottleneck) |
| Biggest failure | **unnecessary tool calls** on no-tool prompts: no-tool accuracy 61.8% |
| Second failure | wrong argument values: argument accuracy 83.4% given the right tool |

Scorer agreement with official BFCL is 100% on these predictions ([P1_scorer_validation.md](P1_scorer_validation.md)).

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa79`. Weights sha256 `dd924a11…c6d3ee`, verified against the Hub LFS hash |
| Benchmark | BFCL v4 single-turn AST, 10 categories, `gorilla@6ea5797`. 3,475 samples; `live_relevance` (16, no gold) excluded |
| Splits (frozen before any run) | `data/splits/bfcl_v4_p1_splits.json`, split hash `7eb46b1b…`. dev = 300 stratified (smoke = 50 ⊂ dev); **holdout = 3,175**. Each sample has a sha256 |
| Primary prompt | **Native**: Qwen2.5 chat template from `tokenizer_config` with the canonical JSON-Schema tools wrapped as `{"type":"function"}`, `add_generation_prompt=True`. Includes Qwen's default system prompt. This is the format SFT will train on |
| Secondary prompt | **BFCL official Qwen-FC** prompt (`QwenFCHandler._format_prompt`): raw BFCL docs with the "Python 3 syntax" hint, and no default system prompt |
| Decoding | Greedy: temperature 0, top_p 1, top_k off, repetition_penalty 1.0, max_tokens 4,096, seed 42. vLLM `generation_config="vllm"`, so Qwen's sampling defaults (top_p 0.8, top_k 20, rep. 1.05) are **not** applied. Official BFCL runs inherit those defaults through the vLLM server, so these numbers are not an exact leaderboard reproduction (D-014) |
| Engine | vLLM 0.17.1, torch 2.10.0+cu128, bf16, max_model_len 16,384, prefix caching off, offline batch. Longest prompt is 6,120 tokens, so prompt + 4,096 always fits |
| Prompt files | `p1_prompts_native.jsonl` sha256 `4ce9f55a…`; `p1_prompts_bfcl.jsonl` sha256 `a3ada211…`. Each prompt's hash is re-checked on the GPU before generation |
| Scoring | Official `bfcl_eval` (primary verdict) plus the custom scorer in `bfcl` mode (breakdowns) |

## Stages

| Stage | Data | Official accuracy | Notes |
|---|---|---|---|
| P1-A CPU evaluator validation | 43,402 synthetic cases | n/a | 99.998% agreement with official |
| P1-B smoke | 50 (dev) | 78.0% | All outputs well-formed; scorers agree 50/50 |
| P1-C pilot | 300 (dev) | 70.7% [65.3, 75.7] | No prompt, parser or decoding change was made after the pilot |
| **P1-D full** | **3,175 (holdout)** | **70.3% [68.7, 71.9]** | **Reported baseline** |
| Reference: all | 3,475 (dev + holdout) | 70.3% [68.8, 71.8] | For comparison with full-BFCL numbers elsewhere |

## Results: frozen holdout

Official BFCL accuracy is the primary number. Tool selection, argument accuracy, no-tool accuracy, hallucination rate and schema validity come from the custom scorer.

| Category | n | Official acc. (native) | 95% CI | Official acc. (BFCL prompt) | Tool sel. | Arg. acc. | No-tool acc. | Halluc. rate | Schema validity |
|---|---|---|---|---|---|---|---|---|---|
| simple_python | 366 | 90.2 | [87.2, 93.2] | 89.6 | 99.2 | 90.9 | n/a | 0.0 | 99.7 |
| multiple | 184 | 85.3 | [79.9, 90.2] | 85.9 | 98.4 | 87.0 | n/a | 0.0 | 98.9 |
| parallel | 183 | 82.5 | [77.0, 88.0] | 80.9 | 90.2 | 93.1 | n/a | 0.6 | 99.0 |
| parallel_multiple | 183 | 77.0 | [71.0, 83.1] | 76.0 | 90.2 | 92.5 | n/a | 0.4 | 99.3 |
| live_simple | 237 | 71.7 | [65.8, 77.2] | 70.9 | 94.5 | 75.6 | n/a | 3.0 | 88.4 |
| live_multiple | 963 | 65.3 | [62.3, 68.3] | 62.6 | 90.6 | 71.4 | n/a | 0.2 | 93.9 |
| live_parallel | 11 | 63.6 | [36.4, 90.9] | 63.6 | 90.9 | 76.0 | n/a | 0.0 | 84.0 |
| live_parallel_multiple | 19 | 57.9 | [36.8, 79.0] | 57.9 | 78.9 | 81.6 | n/a | 0.0 | 95.0 |
| irrelevance | 220 | 67.7 | [61.4, 73.6] | 65.5 | n/a | n/a | 67.7 | 17.8 | 78.1 |
| live_irrelevance | 809 | 60.2 | [56.9, 63.5] | 66.9 | n/a | n/a | 60.2 | 19.4 | 65.3 |
| **Overall (micro)** | **3,175** | **70.3** | **[68.7, 71.9]** | **70.8** | 93.0 | 83.4 | 61.8 | 2.9 | 92.7 |
| Macro over categories | | 72.2 | | 72.0 | | | | | |

Metric definitions:

- **Tool selection**: the multiset of predicted names equals the gold multiset (call-required samples).
- **Argument accuracy**: name-matched gold calls whose arguments are fully BFCL-correct.
- **No-tool accuracy**: no call emitted on `irrelevance` / `live_irrelevance`.
- **Hallucination rate**: predicted calls naming a tool that was not offered, as a share of all predicted calls.
- **Schema validity**: predicted calls whose arguments validate against the offered tool's JSON Schema. A call to a non-offered tool counts as invalid.

### Overall diagnostics (holdout, native prompt)

| Metric | Value |
|---|---|
| Joint accuracy (call-required samples only) | 74.4% |
| No-tool accuracy | 61.8% |
| Missed-call rate (call required, none emitted) | 1.9% |
| JSON validity (tool_call blocks that parse) | 99.6% |
| Parse-failure rate (samples with any bad block) | 0.25% |
| Schema validity (predicted calls) | 92.7% |
| Missing-required-argument rate | 0.37% |
| Invalid-type rate | 0.61% |
| Hallucination rate (calls) | 2.86% |
| Truncated completions (hit 4,096 tokens) | 15 (0.47%). 12 are `live_irrelevance` and still correct; 2 failures are attributed to truncation |
| Avg tool calls per sample | 1.03 |
| Tokens in / out | 2,114,539 / 250,326 (mean output 78.8; p50 43, p95 151) |
| Lenient-parse accuracy (diagnostic) | 70.27%, vs 70.30% official |

**Parsing success is not correctness.** 99.6% of tool-call blocks are valid JSON and 92.7% of calls are schema-valid, yet only 70.3% of samples are correct. The 22-point gap is semantic: choosing to call at all, and getting the argument values right.

### Native vs BFCL prompt

The two formats are statistically indistinguishable overall: 70.3% vs 70.8%. On paired holdout samples, native-only correct = 131 and BFCL-only correct = 146, McNemar χ² = 0.71, p ≈ 0.40. They do trade off:

- The BFCL prompt does better on `live_irrelevance` (+6.7 points). It drops Qwen's default system prompt and makes the model call less.
- The native prompt does better on `live_multiple` (+2.7 points).

Phase 2 keeps the native template, because SFT trains on it.

### Determinism

| Check | Result |
|---|---|
| Same prompts, same batch, rerun (dev 300) | **100% identical text** |
| Batched vs sequential decoding (smoke 50) | 90% identical text, **100% identical official verdict** (both 78%) |

Greedy decoding in vLLM depends on batch composition at the numeric level, so the batch configuration is part of the provenance (D-015).

### Performance (RTX 3090, gpu-node-1)

| Run | n | Generation wall time | Output tok/s | Peak GPU memory |
|---|---|---|---|---|
| Smoke (batch) | 50 | 3.2 s | 958 | 21.7 GB |
| Pilot dev (batch) | 300 | 14.3 s | 1,269 | 22.0 GB |
| Full holdout (batch) | 3,175 | 166.8 s | 1,500 | 21.8 GB |
| Full, BFCL prompt (batch) | 3,475 | 177.9 s | 1,508 | 22.0 GB |
| Single-stream latency (sequential) | 50 | 17.6 s | 174 | 21.5 GB |

- **Single-stream end-to-end latency:** mean 0.35 s, p50 0.25 s, p90 0.65 s, max 1.48 s.
- **Model load:** 10–21 s. The weights take 2.89 GiB, and vLLM pre-allocates 16.5 GiB for KV cache (`gpu_memory_utilization` 0.85). Peak memory therefore reflects the preallocation, not need.

GPU window details are in [P1_gpu_execution.md](P1_gpu_execution.md).

## Caveats

- **Benchmark ceiling.** 15 canonical gold answers (0.64%) fail the official checker because of BFCL quirks. The 84 holdout samples whose gold violates its own schema score 41.7%, vs 71.1% on the rest. Labels were not modified.
- **Greedy vs leaderboard settings** (D-014). The leaderboard's Qwen setup applies Qwen's sampling defaults (top_p 0.8, top_k 20, repetition 1.05), which we turned off. Our numbers are therefore comparable across our own phases, not directly to leaderboard Qwen2.5 entries.
- **Small categories.** `live_parallel` (11) and `live_parallel_multiple` (19) have wide CIs; do not over-read them.
- **No execution metrics.** Execution success and task success are **not reported**, because no executable environment exists for single-turn BFCL. They are deferred to Phase 3.

## Files

| File | Contents |
|---|---|
| `results/P1_baseline_metrics.json` | All conditions, splits and categories; CIs; run metadata; determinism; provenance |
| `results/P1_predictions.jsonl` | 6,950 rows: both conditions, all 3,475 samples. Holds completion, finish reason, tokens, official verdict and error type, custom verdicts, flags and parsed calls |
| `results/P1_error_analysis.csv` | One row per failed sample (native prompt) |
| `results/p1_runs/` | Raw vLLM outputs, per-run metadata, GPU traces, window log |
| `requirements-gpu.lock` | Frozen GPU environment from gpu-node-1 |

Reproduce scoring with `.venv/bin/python -I scripts/p1_evaluate.py`. The prompts come from `scripts/render_prompts.py` and the generation from `scripts/gpu/generate_vllm.py`.
