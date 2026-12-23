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

## Phase 2

**D-007 update · 2026-12-22 · Masking implemented as option (b), by prefix rendering.**
`src/training/masking.py` locates each assistant span as the difference between `render(messages[:i], add_generation_prompt=True)` and `render(messages[:i+1])`. It supervises the reply plus `<|im_end|>`, but not the template's trailing newline. Text segments are tokenized separately, so the masked prefix is token-identical to the inference prompt. Over-length rows are dropped, never truncated. 17 token-level tests pass; 0 boundary inconsistencies over 21,200 rows. *Accepted.*

**D-021 update · Superseded by D-023.**

**D-022 · 2026-12-22 · xLAM cleaning: remove label errors, quarantine schema-invalid samples, apply no corrections.**
- **Removed as label errors:** 212 code expressions given as literal values. Code-taking parameters (`function`, `expression`, `code`, …) are exempt.
- **Quarantined:** 2,127 schema-invalid samples. A deterministic fix (retyping `int` to `number` for float gold values, ~2,066 calls) is documented but not applied: it would alter the tool schema the model sees, and 54,834 clean samples are plenty.
- **Decontaminated** against all BFCL single-turn data held, including the confirmatory set.
- **Deduplicated.**

Result: **55,234 kept** (54,834 train / 400 val). Every removal is written with its reasons; raw records are untouched. *Accepted.*

**D-023 · 2026-12-22 · No-tool decision taxonomy; When2Call is the initial no-tool source, in its natural type mix.**
- **Taxonomy:** six decision types (tool call / no suitable tool / clarification / direct answer / no tool necessary / safety refusal), assigned by documented regexes and checked by manual review.
- **Filtering:** refusals of computable tasks, label conflicts with xLAM calls and equivalent-tool leftovers are removed.
- **When2Call** (13,098 train; 49% no-suitable-tool, 51% clarification) was chosen for natural text, the xLAM tool distribution, and the best post-filter precision (~95% on review).
- **Reserves:** xlam-irrelevance (4,836, synthetic template text) and filtered Glaive (5,819, templated).
- **Known gaps:** no source has faithful direct-answer or safety-refusal data. Clarification data may lower BFCL accuracy, since BFCL has no clarification items; this is tracked as missing calls.

*Accepted for the pilot.*

**D-024 · 2026-12-22 · Confirmatory benchmark, plus disclosure of the observed holdout.**
- **Disclosure:** the P1 holdout results (base model) were observed before Phase 2. The methodology must say so.
- **Confirmatory set:** BFCL v4 `simple_java` (100), `simple_javascript` (50) and `live_relevance` (16), same commit. They are frozen by hash, never scored, and used only for decontamination.
- **When2Call test is rejected as a confirmatory benchmark:** it is built from BFCL v2 live items.

*Accepted.*

**D-025 · 2026-12-22 · SFT settings the brief leaves open.**
- LoRA on all 7 linear projections; cosine schedule with 3% warmup; weight decay 0; grad clip 1.0; AdamW (torch).
- Loss is the mean over the supervised tokens of each optimizer step, the HF Trainer default.
- Eval batch 1, for memory.
- **Pilot sampling is nested and seeded:** one permutation per pool, and each mixture takes a prefix, so E4's xLAM ⊂ E3's ⊂ E2's ⊂ E1's.
- **Pilot length:** 312 steps × 16 = one pass over 4,992 of the 5,000 rows.
- **Token budget per pilot:** E1 2.72 M / E2 2.69 M / E3 2.67 M / E4 2.62 M total tokens; 270 k / 264 k / 258 k / 244 k supervised. The difference comes from no-tool replies being short.
- Merged bf16 checkpoints are evaluated with the P1 vLLM decoding (D-014).

*Accepted.*

**D-026 · 2026-12-22 · Incident: first pilot launch ran with gradient accumulation 1. Aborted, fixed, guarded.**
- **Cause:** while changing the eval batch size I wrote a comment on the line that held `gradient_accumulation_steps=…`, so the argument fell back to its default of 1. The CPU dry run did not catch it, because it overrides accumulation anyway.
- **Response:** caught from the logged `epoch` field after ~2 min of training. I stopped my own job by its pidfile process group; the orchestrator trap restored the service (214 s down).
- **Fix:** `sft_train.py` now asserts that every optimisation-relevant `TrainingArguments` field equals the config, and prints the effective batch.
- **Smoke run unaffected:** it predates the edit, and its accumulation of 16 is confirmed by epoch 0.8 = 320/400.

*Accepted.*

**D-027 · 2026-12-22 · Decoding is not bitwise reproducible across vLLM processes.**
- **Measurement:** the base model's dev completions from P1 and from a P2 rerun with identical engine config are 89.3% text-identical, and 299/300 verdicts agree (70.67% vs 71.00%).
- **Consequence:** dev differences under ~1 pp are within decoding noise.
- **Policy:** pilot comparisons use the E0 rerun from the same window as the paired reference, and the noise floor is reported.

*Accepted.*

**D-028 · 2026-12-22 · Pre-registered selection and final-comparison rules, written before any pilot result was seen.**
- **Mixture selection (dev only):**
  - Pick the E1–E4 mixture with the highest official dev accuracy, subject to: tool-required dev accuracy ≥ that of the same-window E0 minus 2 pp, and JSON validity ≥ 99%.
  - Candidates within 1 pp of the best count as tied; among them, pick the higher tool-required accuracy.
- **"Initial source performs poorly"** means either no E2–E4 satisfies the constraint, or the best E2–E4 does not beat E1 on dev no-tool accuracy by ≥ 5 pp. In that case an alternative audited source (xlam-irrelevance, then Glaive) is tried at the best ratio before scaling up.
- **Scale-up:** about 20,000 rows with the selected mixture (1,250 steps), evaluated on dev. Go to the full audited pool only if dev accuracy improves by ≥ 1 pp over the 5k pilot, with no material regression in tool-required accuracy, no-tool accuracy or JSON validity.
- **Checkpoint selection:** the final checkpoint of each run. There is no intermediate-checkpoint selection on dev, so no dev multiple-comparison.
- **Final holdout comparison:** run once, after selection: base vs the selected SFT model on the frozen 3,175-sample holdout.
  - Statistics: official accuracy with bootstrap CIs, McNemar exact test, paired bootstrap CI of the difference.
  - Also reported: the per-category table and all Brief §7 metrics.
  - Then the confirmatory set (D-024), base vs selected, once.
- **Success targets (brief §10):** +3 pp overall; lower unnecessary-call rate; tool-required accuracy within −2 pp; higher argument-value accuracy; JSON validity ≥ 99%.

*Accepted.*

**D-029 · 2026-12-22 22:16 EST (commit 7df8203) · Pre-registered final-model rule across scale stages.**
Written while the 20k run was still training, before any 20k dev result existed; it fills a gap in D-028.
- The model taken to the holdout is the scale-stage model with the highest official dev accuracy: E2 (5k), S20k, and Sfull if it is run. The D-028 constraints apply (tool-required ≥ same-window E0 − 2 pp; JSON validity ≥ 99%).
- Candidates within 1 pp count as tied; the tie goes to higher tool-required accuracy, then to the smaller run.
- All stages are compared against an E0 rerun in their own window, with E2 re-scored in the same window when available (D-027).

*Accepted.*

**D-030 · 2026-12-22 23:15 EST · Final model is E2 (5k rows, 5% When2Call); no full-pool run.**
Applied mechanically, and committed before any Phase 2 holdout generation.
- **S20k** (20,000 rows, 1,250 steps, same mixture) scores 76.7% on dev, the same as E2's 76.7% in the same window. The gain is 0.0 pp, below the D-028 threshold of +1 pp, so the full-pool run (57,700 rows, ~3 h) is not justified.
- **D-029:** E2 and S20k are tied, and E2 has the higher tool-required accuracy (77.1 vs 76.6). **E2 goes to the holdout.**
- **What the extra data did:** in-distribution loss kept falling (xLAM val 0.032 → 0.027; When2Call 0.606 → 0.501), but dev accuracy did not move. The forgetting probe drifted slightly (general-answer loss 0.654 → 0.695).
- **Final comparison, as pre-registered in D-028:** in one window, base and E2 on the frozen holdout and the confirmatory set, plus single-stream latency on the 50-sample smoke subset. The primary reference is a same-window base-model run; P1's holdout run is reported as well.

*Accepted.*

**D-019 update · 2026-12-22 · Phase 2 window procedure.**
- The service PID now comes from the `:8000` listener (`ss`), with an exact argv and owner check; there is no `pgrep`.
- Windows run detached on the node (`p2_window.sh`); an EXIT trap always restores the service, with the watchdog as backup.
- Restoration also checks a test inference.
- Five windows, 9,953 s of downtime in total, every restore verified.

*Accepted.*

**D-031 · 2026-12-22 · Phase 2 result: pre-registered holdout comparison.**
- **Overall:** E2 75.4% vs same-window base 70.0% on the frozen holdout, +5.4 pp [+4.1, +6.6], McNemar p = 2.4e-16.
- **Where the gain is:** almost entirely the no-tool decision (+15.7 pp). Tool-required +0.5 pp (not significant); argument-value accuracy flat (83.4 → 83.3), so that target is **not met**. Hallucinated tools 3.4% → 0.9% of calls. Missed calls 42 → 65, mostly clarification questions learned from When2Call.
- **Confirmatory set:** inconclusive (+1.8 pp [−0.6, +4.8], n = 166).
- **Official-scorer bridge fix:** entries are now loaded as `evaluate_task` loads them (`include_language_specific_hint=False`). Python-category verdicts are unchanged (3,175/3,175 re-verified); without the fix the Java checker crashed.

*Accepted.*

**D-032 · 2026-12-22 · Phase 3 recommendation: GO (environment build); SFT checkpoint for GRPO = E2.**
- **Why:** SFT fixed the invocation decision, but not argument values, which are now 47% of failures, nor the clarification side effect. Both need execution feedback rather than more imitation data: 5k → 20k rows gave 0.0 pp on dev.
- **Carry-over risks:**
  - bf16 merge precision (evaluate GRPO on the same merged path, or use unmerged LoRA consistently);
  - mild drift in general answers (+6% loss on the probe); no general-capability benchmark yet;
  - the clarification over-generalisation (consider when2call no-suitable-tool-only data, or reward on defaults).
- Full-pool SFT and a no-suitable-tool-only ablation remain open follow-ups, not run.

*Proposed; needs approval.*
