# grpo-tool-calling

**Agent Tool Calling Post-Training with Supervised Fine-Tuning and Group Relative Policy Optimization**

This research code studies how post-training (SFT, then execution-grounded GRPO) improves an LLM's ability to:

- choose the right tool, or none;
- produce valid, correct arguments;
- chain calls, interpret results and recover from failures;
- do all of this with as few unnecessary calls as possible.

The focus is training and evaluation, not a new agent framework.

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`, with 7B as a scaling check.
- Compute: one RTX 3090 (`gpu-node-1`).

**Status:** Phase 1 (baseline evaluation) is complete and awaiting review. See [ROADMAP.md](ROADMAP.md) and [DECISIONS.md](DECISIONS.md).

**Baseline result:** Qwen2.5-1.5B-Instruct scores **70.3%** official BFCL v4 single-turn accuracy on the frozen holdout (n = 3,175; 95% CI [68.7, 71.9]). Its main weaknesses are unnecessary tool calls on no-tool prompts and wrong argument values. Details: [P1_baseline.md](reports/P1_baseline.md).

## Quick start (CPU)

```bash
make setup              # uv venv (Python 3.11) with pinned requirements-cpu.txt
make dataset-download   # pinned revisions + sha256 manifests in data/manifests/ (~0.4 GB)
make dataset-audit      # -> results/P0_dataset_audit_stats.json
make test               # unit tests + data checks (data tests skip if data/raw is absent)
```

`Salesforce/xlam-function-calling-60k` is gated. Accept its terms on Hugging Face with the account whose token is in `~/.cache/huggingface/token` before running `dataset-download`.

## Phase 1 evaluation

```bash
make setup-bfcl         # official BFCL scorer (bfcl_eval @ gorilla 6ea5797) in .venv-bfcl
make splits-freeze      # one-time; frozen dev/holdout split (refuses to overwrite)
make prompts-render     # native + BFCL-official prompts with sha256 hashes
make scorer-validate    # custom vs official scorer on 43k synthetic cases
# GPU (gpu-node-1 only; opening a window stops the shared vLLM service and needs approval):
make gpu-deploy gpu-window-open baseline-smoke baseline-pilot baseline-full gpu-window-close
make baseline-fetch baseline-score   # -> results/P1_baseline_metrics.json, predictions, error CSV
```

## Layout

| Path | Contents |
|---|---|
| `src/datasets/` | canonical schema and validator (`schema.py`), type normalization, source adapters (xLAM, Glaive, BFCL) |
| `src/evaluation/` | native Qwen tool-call parser (`parser.py`, lenient and BFCL-exact modes); scorer, metrics and error taxonomy (`scorer.py`) |
| `scripts/` | downloads, audit, split freezing, prompt rendering, official-scorer bridge, scorer-validation suite, P1 evaluation |
| `scripts/gpu/` | vLLM generation and the GPU window procedure (open, watchdog, close, stage runner) |
| `tests/` | schema, adapter, parser and scorer tests, plus real-data checks |
| `configs/` | draft configs for later phases |
| `data/manifests/` | tracked provenance: repo, revision, license, sha256 per file |
| `data/raw`, `data/processed`, `checkpoints/` | git-ignored |
| `reports/` | P0: [dataset audit](reports/P0_dataset_audit.md) (updated with xLAM), [infrastructure](reports/P0_infrastructure.md). P1: [baseline](reports/P1_baseline.md), [scorer validation](reports/P1_scorer_validation.md), [error analysis](reports/P1_error_analysis.md), [GPU execution](reports/P1_gpu_execution.md), [BFCL multi-turn investigation](reports/P1_bfcl_multiturn_investigation.md) |
| `results/` | tracked metrics |

## Canonical sample

```json
{
  "sample_id": "example-001",
  "source": "dataset_name",
  "task_type": "single_step",
  "messages": [{"role": "user", "content": "Find the current status of order 123"}],
  "tools": [{"name": "get_order_status", "description": "Retrieve order status",
             "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                            "required": ["order_id"]}}],
  "expected_tool_calls": [{"name": "get_order_status", "arguments": {"order_id": "123"}}],
  "argument_options": null,
  "alternative_tool_calls": null,
  "order_sensitive": false,
  "metadata": {}
}
```

- `task_type` is one of `single_step | parallel | multi_step | no_tool | multi_turn`.
- `argument_options` lists every acceptable value per argument and whether the argument may be omitted.
- `alternative_tool_calls` lists other complete valid answers.

`validate_sample()` checks the structure first. It then checks that each call names a provided tool, that required arguments are present and no undeclared ones appear, and that the values validate against the tool's JSON Schema.

## Rules this project follows

- Only `gpu-node-1` is used, and existing services are stopped only with approval.
- No private data, paid APIs or real external tool actions.
- Benchmark answers are never used for training. Holdouts are frozen before training.
- Negative results are reported. Nothing is pushed automatically.
