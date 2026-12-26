# Paper 1 Unified Tool Routing Benchmark (UTRB), D-093

The canonical location for Paper 1's cross-method evaluation. Earlier datasets, reports, checkpoints and result paths are unchanged; this directory adds manifests over them.

## Permanent evaluation policy

| Role | Dataset | Status |
|---|---|---|
| **Fixed primary benchmark** (every method, every future method) | **UTRB-v1**: the N2 eval items minus 32 training-overlapping requests. 568 requests × K = 5, 10, 20, 50, 100 = 2,840 items. Manifest: `manifests/utrb_v1.json`. | Development-era; **inspected** since D-086; **not** a confirmation set |
| **Independent sealed final confirmation** | N2-confirm2: 610 requests × 5 K, of which 609 are eligible for a common comparison (p034485 excluded, `results/PT_N9_confirm2_exclusions.json`) | Sealed; evaluated only after every method and protocol is frozen, with explicit approval (`PT_N8_CONFIRM_APPROVED`) |
| **Diagnostic sets** (supplement, never replace) | N9 diag (density triples; sealed), the legacy PT test / PT-R1 confirm / scale set, Baseline confirm | Reported in separate tables |
| **Training / development** | PT train / dev, N2 train / dev, N9 train / dev, Baseline train / dev | Thresholds, prompts, checkpoints and hyperparameters are tuned on dev only |

**Rules:**
- The primary benchmark is never replaced when a new training method appears.
- A diagnostic set never stands in for a primary cell.
- A missing cell stays missing: it is never filled from another dataset.

## Evaluation protocols (separate; never silently combined)

| Protocol | Definition | Output |
|---|---|---|
| **Joint routing** | R_name prompt (`routing/conditions.py`, `SYSTEM_NAME`); greedy (temperature 0, top-p 1, seed 42, max 32 tokens); parsed by `parse_greedy` | exactly one candidate tool name or `NO_CALL`; anything else is `invalid_output` |
| **Forced choice** | The same prompt; decoding constrained to the candidate names (`structured_outputs.choice`); tool items only | one candidate; NO_CALL impossible; a failed constraint is `invalid_output`, counted wrong |
| **Calibrated routing** | Call iff first-token S1 = log p_call − log p_nc ≥ τ, with τ fitted on **N2 dev only** (maximising dev joint accuracy); the tool comes from forced choice | as joint |
| **Native tool calling** | The model's chat-template tool interface (`N_name` conditions) | a separate protocol; no primary cells yet |
| **Traditional routers** | BM25 / keyword (and, when run, bge-m3) over the same request and the same candidate names and descriptions; NO_CALL threshold tuned on N2 dev | as joint; forced = argmax score |

**Fixed for every comparable method:** the request, candidate tools, descriptions, candidate order (stored in the item), routing instructions, output semantics and scoring rule (`utrb_validate.score`). `utrb_validate.validate_predictions` / `validate_config` reject files and configurations that deviate.

## Metrics (denominators)

| Metric | Numerator / denominator |
|---|---|
| Overall | correct_tool + correct_no_call / all items (2,840) |
| NO_CALL | correct_no_call / NO_CALL items (735) |
| Correct tool | correct_tool / tool items (2,105); a missed call counts as wrong |
| Forced choice | forced correct / tool items (2,105) |
| K = 50, K = 100 | overall accuracy on the items at that K (568 each) |
| High density | correct tool / tool items in the top tercile of distractors with cosine ≥ 0.70 to the gold, **within each K** (456) |
| Unseen tools | correct tool / unseen-track tool items excluding 80 functional-alias items (645) |
| Held-out families | correct tool / held-out-family items (710); **invalid (†)** for models whose training contains those tools |
| Unnecessary call | NO_CALL items answered with a tool / NO_CALL items |
| Missed call | tool items answered NO_CALL / tool items |
| Wrong tool | tool items answered with another tool / tool items |
| Invalid | invalid outputs / all items |
| Call precision / recall | called tool items / all called items; called tool items / tool items |
| Call AUROC | S1, tool vs NO_CALL items (first-token score; not available for API models) |
| Latency p50 / p95 / p99 | per-request wall time in the producing window (48 concurrent workers): within-window only |

**Statistics:**
- **CIs:** paired, request-clustered bootstrap (4,000 resamples, seed 93001) on common items only.
- **Seeds:** multi-seed results are reported separately from single-seed rows.

## Contents and reproduction

| File | Purpose |
|---|---|
| `utrb_common.py` | dataset / training-set definitions, registry, text-overlap index |
| `utrb_audit.py` | → `results/UTRB_inventory.json`, `results/UTRB_contamination.json` |
| `utrb_build.py` | → `manifests/utrb_v1.json` (item ids, exclusions with reasons, annotations) |
| `utrb_registry.py` | → `registry/models.json` |
| `utrb_coverage.py` | → `registry/predictions.json`, `results/UTRB_coverage.json` |
| `utrb_compare.py` | → `results/UTRB_comparison.json` (primary and legacy tables) |
| `utrb_quality.py` | → `results/UTRB_quality.json`; deferred human-validation packet (`manifests/human_validation_packet.json`; data gitignored) |
| `utrb_validate.py` | the validation rules; validates every file the primary table uses |
| `utrb_tables.py` | → `tables/*.md` |

```
.venv/bin/python paper1-post-training/benchmark/utrb_audit.py
.venv/bin/python paper1-post-training/benchmark/utrb_build.py
.venv/bin/python paper1-post-training/benchmark/utrb_registry.py
.venv/bin/python paper1-post-training/benchmark/utrb_coverage.py
.venv/bin/python paper1-post-training/benchmark/utrb_compare.py
.venv/bin/python paper1-post-training/benchmark/utrb_quality.py
.venv/bin/python paper1-post-training/benchmark/utrb_validate.py
.venv/bin/python paper1-post-training/benchmark/utrb_tables.py
.venv/bin/python -m pytest -q tests/test_utrb.py
```

**Notes on reproduction:**
- Use `.venv` (numpy 2.x): it reproduces the N2 tool families exactly, and the build asserts this.
- Inputs are the gitignored `data/processed/**` files plus the stored predictions in `results/pt_runs` and `results/paper1_runs`. Kimi rows come from the sibling `bedrock-runtime` repository.

**Adding a method:**
1. Evaluate it on `data/processed/pt/n2/eval.jsonl` (the manifest selects UTRB-v1) with the protocol above.
2. Register it in `utrb_registry.py`.
3. Rerun `utrb_coverage.py`, `utrb_compare.py` and `utrb_validate.py`.
