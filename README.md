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

**Status:** Phase 0 is complete (setup, dataset audit, canonical schema). See [ROADMAP.md](ROADMAP.md) and [DECISIONS.md](DECISIONS.md).

## Quick start (CPU)

```bash
make setup              # uv venv (Python 3.11) with pinned requirements-cpu.txt
make dataset-download   # pinned revisions + sha256 manifests in data/manifests/ (~0.4 GB)
make dataset-audit      # -> results/P0_dataset_audit_stats.json
make test               # unit tests + data checks (data tests skip if data/raw is absent)
```

`Salesforce/xlam-function-calling-60k` is gated. Accept its terms on Hugging Face with the account whose token is in `~/.cache/huggingface/token` before running `dataset-download`.

## Layout

| Path | Contents |
|---|---|
| `src/datasets/` | canonical schema and validator (`schema.py`), type normalization, source adapters (xLAM, Glaive, BFCL) |
| `scripts/` | `download_data.py` (pinned downloads), `dataset_audit.py` |
| `tests/` | schema, adapter and real-data tests |
| `configs/` | draft configs for later phases |
| `data/manifests/` | tracked provenance: repo, revision, license, sha256 per file |
| `data/raw`, `data/processed`, `checkpoints/` | git-ignored |
| `reports/` | phase reports: [P0 dataset audit](reports/P0_dataset_audit.md), [P0 infrastructure](reports/P0_infrastructure.md), [P1 plan](reports/P1_baseline_plan.md) |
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
