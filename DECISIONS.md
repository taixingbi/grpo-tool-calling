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

---
## Phase 1 (2026-12-22)

**D-008 update · xLAM audited.**
HF access was granted and the real-data audit is complete (reports/P0_dataset_audit.md). xLAM stays the primary SFT dataset, with conditions:
- Decontaminate against BFCL: drop exact-query, template and tool-schema matches, 2,565 samples (4.3%).
- Drop real label errors.
- **Add no-tool data.** xLAM has 0 no-tool samples, while unnecessary calls are 42% of baseline failures.

*Accepted. The final SFT mix is decided in P2-A on the dev split.*

**D-011 · xLAM required-parameter rule.**
A parameter is required only if its type string is not marked `optional` **and** it has no non-empty default. The card says there is a `required` boolean; the data has none. 2,991 of 3,757 omitted "required" args have defaults. *Accepted (supersedes the D-004 risk note).*

**D-012 · The official BFCL scorer is the primary verdict; the custom scorer gives breakdowns.**
- `bfcl_eval` @ gorilla 6ea5797 runs in its own venv (`.venv-bfcl`).
- `soundfile` was added because `qwen_agent` imports it without declaring it.
- The checker is given the `Qwen/Qwen3-1.7B-FC` registry entry, which uses the same `QwenFCHandler` and `underscore_to_dot=False`, because Qwen2.5 is not registered at this commit.
- Custom-scorer agreement in `bfcl` parse mode: 99.998% (suite) and 100% (real predictions).

*Accepted.*

**D-013 · Parallel calls use bipartite matching in the custom scorer.**
BFCL uses greedy matching. Greedy fails a valid one-to-one assignment in 1 of 43,402 suite cases and in 0 real predictions. It is kept and documented, and never used for the headline metric. *Accepted.*

**D-014 · Decoding is strict greedy with generation-config defaults disabled.**
vLLM `generation_config="vllm"`; temperature 0, top_p 1, top_k off, repetition_penalty 1.0, max_tokens 4096 (the BFCL budget), max_model_len 16384. The BFCL leaderboard's vLLM server applies Qwen's defaults (top_p 0.8, top_k 20, rep. 1.05), so our numbers are comparable across our own phases, not identical to the leaderboard setup. *Accepted.*

**D-015 · Batch configuration is part of provenance.**
- Same prompts in the same batch gave 100% identical text.
- Batched vs sequential decoding gave 90% identical text and 100% identical verdicts on the smoke set.

All compared runs must use the same batch mode. *Accepted.*

**D-016 · BFCL frozen splits.**
- dev: 300 (stratified, ≥5 per category; smoke = 50 ⊂ dev).
- holdout: 3,175.
- Seed 42, split hash `7eb46b1b…`.

The script refuses to overwrite. Prompt, parser and decoding choices may use only dev. **The holdout is reported, never tuned on.** *Accepted.*

**D-017 · Two prompt conditions.**
- Native Qwen chat template: **primary**, the SFT format.
- BFCL official Qwen-FC prompt: secondary, for comparability.

They are statistically indistinguishable overall (70.3% vs 70.8%, McNemar p ≈ 0.40) but differ by category. *Accepted.*

**D-018 · Benchmark labels are never modified.**
15 canonical gold answers fail the official checker, and 84 holdout samples have schema-invalid gold. All stay in the frozen holdout. Later phases also report accuracy without them, as a sensitivity analysis. *Accepted.*

**D-019 · GPU window procedure.**
- Detached watchdog with a forced-restore deadline.
- Restore with the verbatim original launch line.
- Health, `/v1/models`, version and a chat check after restore.
- Prompts hashed and re-verified on the node.
- Separate GPU venv (`~/grpo-tool-calling/.venv-gpu`, frozen to `requirements-gpu.lock`); the existing conda env is never touched.

Incident fix: never pipe the launcher, and never `pgrep -f` with patterns that match one's own shell. *Accepted.*

**D-020 · BFCL multi-turn is evaluation-only.**
- It is the preferred multi-step benchmark: stateful, deterministic, scripted users, no paid API.
- It is not a training source: 200 base scenarios, `eval` execution, global state, sparse reward.
- Phase 3 builds its own training environment with safe dispatch and per-rollout reset.

*Proposed; needs approval at Phase 3.*

**D-021 · Glaive no-tool subset is usable only after filtering.**
- 9,699 deduplicated samples split into 1,801 refusals (true no-tool), 4,604 clarifications (missing-information data) and 3,294 other (largely label noise, dropped).
- Very templated.
- It competes with `xlam-irrelevance-7.5k` and `When2Call`, neither audited yet.

*Open until P2-A.*
