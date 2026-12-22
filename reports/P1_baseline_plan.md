# P1 — Baseline evaluation plan (approved and executed; kept as the original plan)

> **Executed 2026-12-22. Results: [P1_baseline.md](P1_baseline.md).** Where execution differed from this plan:
> - **Splits.** The BFCL dev (300) and holdout (3,175) splits are frozen and BFCL is used for all evaluation. The xLAM in-distribution, unseen-tool and unseen-task holdouts move to P2-A, because they depend on the final SFT data mix.
> - **Generation budget.** max_tokens is 4,096 and max_model_len 16,384, not the planned 512 / 8,192. This matches BFCL's budget, so truncation is measured rather than imposed.
> - **Prompt conditions.** The BFCL-official prompt was added as a second condition.
> - **Scorer validation.** It used a 43,402-case synthetic suite plus all real predictions, rather than a 300-sample subset.

Goal: measure `Qwen/Qwen2.5-1.5B-Instruct@989aa79`, with no training, on a frozen BFCL v4 holdout and a frozen in-distribution holdout. Use deterministic decoding and record every run's provenance. Nothing in this plan trains a model.

## P1-A. Evaluation framework (CPU work, no GPU needed)

| Component | Design |
|---|---|
| Prompt rendering | Qwen native template (`tokenizer.apply_chat_template(messages, tools=...)`). The tools go in the system block and the stock Qwen system prompt is used. BFCL `system` messages are passed through. |
| Inference adapter | One interface (`generate(prompts, cfg) -> completions + token counts + latency`) with two backends: **vLLM** (gpu-node-1, offline `LLM.generate`) and **HF transformers** (local CPU/MPS, for smoke tests and CI). Same rendered prompt strings for both. |
| Tool-call parser | Extract every `<tool_call>…</tool_call>` block and `json.loads` it. Text with no block is a no-tool answer. Parse failures are recorded with their raw text and never silently dropped. Lenient fallback for an unclosed final tag is counted separately. |
| Validation | (1) JSON parse, (2) `name` exists among offered tools (otherwise **hallucination**), (3) JSON Schema validation of the arguments against the tool's normalized schema: missing required, unknown arg, wrong type, enum violation. |
| Matching | Tool name exact. Arguments per BFCL rules: each gold param must equal one of `argument_options.values`, or be absent if `omittable`. Unknown args fail. String normalization follows BFCL (case- and whitespace-insensitive, punctuation-stripped), numbers int≈float, lists order-sensitive unless BFCL says otherwise. **Parallel calls are matched as a multiset** (Hungarian / greedy one-to-one matching over calls). Alternative full answers are accepted when present. |
| Cross-check | Run the official `bfcl_eval` AST checker (pinned commit) on the same predictions for a 300-sample subset. Our scorer must agree on ≥ 99% of per-sample verdicts, otherwise we investigate before reporting. |
| Aggregation | Per sample, then per category (BFCL), per task type, and overall: micro (sample-weighted) and macro (category-averaged). |
| Error categories | `parse_error`, `no_call_when_required`, `call_when_none_required`, `hallucinated_tool`, `wrong_tool`, `missing_required_arg`, `unknown_arg`, `type_error`, `wrong_value`, `wrong_call_count`, `truncated_output`. |

## P1-B. Splits (frozen before any training)

| Split | Construction |
|---|---|
| **BFCL frozen holdout** | All 3,475 converted single-turn samples (ids + sha256 written to `data/splits/bfcl_v4_holdout.json`). Never used for training, prompt tuning or checkpoint selection. |
| xLAM train / validation / frozen in-distribution holdout | *Blocked on xLAM access.* Grouped split by **template group** (entity- and number-masked query key) so near-duplicates never straddle splits. |
| Unseen-tool holdout | Hold out whole **tool families** (tool-name prefix / API category clusters) from xLAM training. Their definitions are provided only at inference. |
| Unseen-task holdout | Hold out whole **query templates** (masked-query groups), plus all parallel-multiple samples for selected categories. |
| Leakage checks (scripted, must pass) | Exact and near-duplicate (normalized text) across splits = 0. Shared 8-gram rate train↔holdout reported. Tool-name overlap train↔unseen-tool holdout = 0. BFCL↔train contamination report (§3 of the P0 audit, repeated for xLAM). |

The split manifest stores the source revision, split seed, id lists and a hash of the id lists. Freezing is enforced: the split script refuses to overwrite an existing frozen version.

## P1-C. Metrics

| Metric | Definition (over the samples where it applies) |
|---|---|
| Tool Selection Accuracy | Samples that need calls: the predicted multiset of tool names equals the gold multiset. |
| Argument Accuracy | Among calls with the correct tool, the fraction whose arguments all match. Also reported per argument. |
| Schema Validity | Predicted calls that parse **and** validate against the offered tool's schema. BFCL gold itself is only 97.4% schema-valid; this ceiling is reported. |
| Joint Accuracy | Sample-level: every call correct (tool and arguments), with count matching. **Primary metric.** |
| No-Tool Accuracy | On `no_tool` samples, the fraction with zero calls. Also reported: the false-abstention rate on call-required samples. |
| Hallucination Rate | Calls whose name is not among the offered tools, divided by all predicted calls. |
| Missing / Invalid Argument Rate | Calls missing a required arg, or with an arg failing its type or enum, divided by calls to a correct tool. |
| Execution / Task Success | **Not reported in P1.** No executable environment exists for this data yet (Phase 3). |
| Avg tool calls; tokens (in/out); latency | Per sample, from the inference backend. Latency is reported only for vLLM runs, with batch settings recorded. |

Uncertainty: 95% bootstrap CIs (10k resamples, seed 42) for each headline metric. Later phases compare models with paired tests on identical ids (McNemar, paired bootstrap).

## P1-D. Run stages

| Stage | Data | Backend | Purpose |
|---|---|---|---|
| Smoke | 50 BFCL samples, stratified across all 10 categories | local HF/MPS **or** vLLM | Parser, scorer and provenance end to end; checked manually |
| Pilot | 300 BFCL samples, stratified (includes the 50) | vLLM on gpu-node-1 | Scorer cross-check vs official BFCL; error taxonomy |
| Full | all 3,475 BFCL + xLAM in-distribution holdout (when unblocked) | vLLM on gpu-node-1 | Reported baseline |

Decoding: temperature 0, top_p 1, max_new_tokens 512, seed 42, `max_model_len` 8192. Every run records the git commit, model revision, tokenizer and chat-template hash, dataset revision, split hash, decoding config, backend and version, GPU, and wall time.

Deliverables: `reports/P1_baseline.md`, `results/P1_baseline_metrics.json`, `results/P1_predictions.jsonl`, `results/P1_error_analysis.csv`.

## GPU window needed (requires approval)

The pilot and full runs need the existing 7B vLLM service on gpu-node-1 stopped for about 30–60 minutes. The procedure:

1. Re-inspect with `nvidia-smi` and check `/health`. Confirm no active requests (check the tail of `~/vllm.log`).
2. **Only after your explicit go-ahead**: `kill -TERM 171246`, the APIServer. Wait for the GPU memory to free.
3. Run the baseline in a **separate, pinned venv** (do not modify the existing `vllm` conda env).
4. Restore with the exact recorded launch line (`reports/P0_infrastructure.md`).
5. Verify: `/health` 200, `/v1/models` lists Qwen2.5-7B-Instruct, and GPU memory is back to ~20 GB.

The alternative with no GPU window: run smoke and pilot locally on Apple Silicon (HF transformers, MPS). Estimated 1–3 h for 300 samples. It is slower and its numerics differ slightly from vLLM, so it is used only for smoke and pilot, never for the reported baseline.

## Acceptance criteria to finish Phase 1

- [ ] Parser and scorer unit tests cover every error category. Scorer agrees ≥ 99% with official BFCL on the 300-sample pilot.
- [ ] Splits frozen and hashed, and all leakage checks pass.
- [ ] Full baseline reported with CIs, the per-category table and the error taxonomy.
- [ ] Provenance recorded for every run. The vLLM service is restored and healthy.
- [ ] Results reviewed by you before any SFT.
