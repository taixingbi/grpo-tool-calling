# Decision log

Format: ID · date · decision · why · status. Newest at the bottom.

**D-001 · 2026-12-22 · Project location.**
`/Volumes/kingston/paper/platform7-RL/grpo-tool-calling`, next to `grpo-llm-diagnosis` and `grpo-security`. Its conventions (uv venv, CPU/GPU Docker targets, pinned requirements, `python -I` scripts) are copied from `grpo-llm-diagnosis`. *Accepted.*

**D-002 · 2026-12-22 · Independent benchmark is BFCL v4 from GitHub `ShishirPatil/gorilla@6ea5797`, not the HF v3 mirror.**
The repo is the maintained version of record, and the HF dataset only ships v3 files. Only the 11 single-turn AST categories are used for P1. `live_relevance` (16) is excluded because it has no gold answers. *Accepted.*

**D-003 · 2026-12-22 · Canonical schema extends the brief's example.**
Added `argument_options` (per-argument acceptable values plus an omittable flag, BFCL-style), `alternative_tool_calls` (other complete valid answers), `order_sensitive`, and a free-form `metadata` field. Task types are `single_step`, `parallel`, `multi_step`, `no_tool` and `multi_turn`. *Why:* BFCL gold is inherently multi-answer, and parallel calls are unordered. *Accepted.*

**D-004 · 2026-12-22 · Tool parameters are normalized to JSON Schema draft 2020-12.**
BFCL type names (dict/float/tuple/any) and xLAM Python type strings ("List[int], optional") are mapped. Unknown types become unconstrained instead of producing invalid schemas. For xLAM, a parameter is required unless its type is marked optional. *Why:* one validator for all sources. *Risk:* the xLAM required-ness rule is unverified on real data; check it at the xLAM audit. *Provisional.*

**D-005 · 2026-12-22 · Undeclared arguments count as invalid**, unless the schema sets `additionalProperties` truthy. *Why:* in tool calling an undeclared argument is a hallucination, even though plain JSON Schema allows it by default. *Accepted.*

**D-006 · 2026-12-22 · BFCL is scored against acceptable-value lists, never by schema validity of gold.**
Measured: 90/3,475 BFCL gold labels violate their own tool schemas. *Accepted.*

**D-007 · 2026-12-22 · SFT loss masking needs a custom mechanism.**
Qwen2.5's chat template has no `{% generation %}` markers, so TRL `assistant_only_loss` will not work as shipped. Options: (a) a patched template with generation markers, validated to render byte-identically; (b) completion-only masking on the `<|im_start|>assistant\n` boundary. To be decided in P2-A with a token-level masking unit test. *Open.*

**D-008 · 2026-12-22 · Primary SFT dataset is xLAM-60k, conditional on its audit.**
Glaive is measured as weak for tool selection: ≤2 tools offered, 1,071 tool names, no parallel calls, 24% exact duplicates. xLAM has no no-tool samples (reported), so it needs a no-tool companion. The fallback is ToolACE plus deduplicated Glaive. *Provisional, blocked on HF gated access.*

**D-009 · 2026-12-22 · Existing gpu-node-1 vLLM (Qwen2.5-7B, port 8000) is left untouched in P0.**
Its original launch command is recorded in `reports/P0_infrastructure.md`. Any stop requires explicit approval, and restoration uses the recorded line plus a health check. *Accepted.*

**D-010 · 2026-12-22 · τ-bench deferred.**
It requires an LLM user simulator (default: a paid API). The multi-step evaluation is reconsidered at P3; candidates are BFCL multi-turn (executable, no simulator) and τ²-bench with a local simulator. ToolSandbox could not be located. *Open.*
