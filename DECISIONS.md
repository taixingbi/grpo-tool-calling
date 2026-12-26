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

## Phase 3

**D-032 update · 2026-12-23 · Approved.** Phase 3 started; E2 is frozen (hashes re-verified: merged `a682bfe9…`, adapter `64afff5d…`, `results/P3_checkpoint_record.json`). No further SFT.

**D-033 · 2026-12-23 · Environment design.**
- A purpose-built, deterministic, stateful Python environment (`src/environment/`), not a general agent framework.
- 15 allowlisted tools in three domains over synthetic fixtures. Each task gets its own world seed, rebuilt on every `reset`. The world hash is pinned in the task file and checked at reset.
- **Execution order per call:** budget → allowlist → JSON object → JSON Schema (draft 2020-12, `additionalProperties: false`) → defaults → injected failure → handler on a scratch copy → commit only on success. Rejected and failed calls therefore cannot change state.
- **No dynamic execution:** no `eval`/`exec`/subprocess/network; `calculate` uses an AST walker with magnitude and exponent bounds.
- **Time zones:** pinned `tzdata` 2026f; fixed clock Wed 2026-03-11 09:00 America/New_York, between the US (Mar 8) and EU (Mar 29) DST changes on purpose.
- **Cost and latency:** simulated per-tool values, accounted but not slept; measured wall-clock is reported separately.

*Accepted.*

**D-034 · 2026-12-23 · Task splits are grouped, never random rows.**
- 31 families × 4 templates.
- **Core families (24):** templates t0/t1 → train, t2 → dev, t3 → `holdout_id`. So the "in-distribution" holdout means seen families with a held-out phrasing or structure template and fresh worlds.
- **`holdout_unseen_family`:** 4 families never seen in train or dev (multi-evidence, calendar read-vs-write, empty search, multiple valid paths).
- **`holdout_unseen_tool`:** 3 families requiring `convert_timezone` and/or `lookup_reference_data`. No train/dev task requires these tools, but they stay visible in every prompt.
- **Failure-recovery wrappers:** they reuse other families' generators with the same template index, so no phrasing crosses splits (checked: 0 prompts shared across splits).
- **Seeds:** pilot 3001; full 3101; hashes in `data/manifests/derived/p3_tasks.json`.

*Accepted.*

**D-035 · 2026-12-23 · Validation semantics.**
- Success is decided from execution: the state diff, the trace of successful calls with their effective arguments, and deterministic checks on the final text. Trajectories are never matched against the oracle.
- **Implicit hard checks on every task:**
  - a final answer was given (not cut off by a limit);
  - no unintended state change;
  - at most 20 numbers in the answer (anti number-spraying; added after a spray of 0–100 passed unit-conversion tasks).
- **No-tool tasks are strict:** no-suitable-tool, direct-answer and required-information-missing tasks fail on any tool call, mirroring BFCL irrelevance.
- **Permanent-failure tasks** require trying the failing tool, at most 3 attempts, acknowledging the failure, and no invented numbers. Added after a blanket refusal passed them.
- **Efficiency budgets** (cost, redundancy) are soft: reported, not part of `success`.

*Accepted.*

**D-036 · 2026-12-23 · BFCL multi-turn: independent evaluation only, safe executor.**
- **Problems in the official executor:**
  - it `eval`s model-produced strings behind a bypassable name denylist;
  - it keeps instances in module `globals()`, so a same-process re-run reuses mutated state (demonstrated: `results/P3_bfcl_mt_official_path_audit.json`);
  - `QwenFCHandler.decode_execute` can `eval` string items.
- **Our path:** execution runs in `.venv-bfcl` sidecar processes (`scripts/bfcl_mt/`). Calls are parsed with `ast`, with literal arguments only and an explicit per-entry registry. Decoding raises instead of calling `eval`.
- **Equivalence:** ground truth through the official executor and through ours is identical: 800 entries, 3,336 turns, 4,625 calls, 0 mismatches. The official checker with our executor accepts ground truth as the model answer for 800/800.
- **Official scoring code is otherwise used unchanged:** `_evaluate_single_multi_turn_entry` and `multi_turn_checker`.
- **Prompting:** the native Qwen2.5 template, as in D-017.
- **Never used for training.** The four variants share 200 scenarios, so statistics cluster by scenario.

*Accepted.*

**D-037 · 2026-12-23 · Evaluation protocol, pre-registered before any LLM run in the environment.**
- **Fixed before any model output was seen:**
  - **System prompt:** `SYSTEM_PROMPT_SHA256` in `src/environment/rollout.py`.
  - **Tools:** all 15 shown on every task.
  - **Limits:** 8 model turns, 10 tool calls, 12k prompt tokens, 1,024 output tokens per turn.
  - **Decoding:** greedy, D-014 settings, prefix caching on for multi-turn throughput, `max_model_len` 32,768.
  - **Same for both models:** prompts, tools, budgets, task instances and environment seeds are identical for Base and E2.
- **Order of runs:** smoke (16) → pilot (80) in window 1; full evaluation in window 2 only if the pilot shows no pipeline defect.
- **Primary comparison:** task success, E2 vs base, on the three holdouts pooled (n = 402). Exact McNemar plus a paired bootstrap, and a cluster bootstrap over templates (tasks within a template are correlated).
- **Secondary:** per split, per category, the metric list in `scripts/p3_evaluate.py`, BFCL multi-turn, and the general-capability suite.
- **No selection:** nothing (model, prompt, budget) is selected in Phase 3; dev and pilot serve only as pipeline checks.

*Accepted.*

**D-038 · 2026-12-23 · Phase 4 readiness criteria (pre-registered).** GO requires all of:
1. all environment quality gates pass;
2. headroom: E2 holdout task success ≤ 90%;
3. learnability: with E2 sampled at T = 1.0, n = 4 on the train split, at least 25% of train tasks have mixed outcomes (non-zero group reward variance);
4. the reward components separate the seven reference behaviours;
5. a general-capability baseline exists for base and E2;
6. the shared service is restored and verified after every window.

A failure on 2 or 3 is NO-GO for GRPO on this environment as built, but not for the project.

*Accepted.*

**D-039 · 2026-12-23 · General-capability regression suite.**
- **Components:**
  - GSM8K test (200);
  - NQ-Open validation (200);
  - IFEval (150 of the 446 prompts whose instruction types are all checkable without nltk/langdetect, 21 of 25 types, strict prompt-level);
  - with all 15 environment tools present: 100 NQ (correct only with no tool call) and 50 GSM8K.
- Seeded sample (3201), pinned revisions, ~0.84 MB.
- **Never training data.** It establishes the regression baseline for base and E2; it is not used for selection in Phase 3.

*Accepted.*

**D-040 · 2026-12-23 · Window 1 (smoke + pilot) findings; validator fixes before the full run.**
- **Window 1:** 118 s of downtime, restore verified. Smoke 16/16 and pilot 80/80 episodes ran with no pipeline error, for both models.
- **Pilot task success:** base 37.5%, E2 42.5%. This is a pipeline check, not a result (D-037).
- **Pilot failures, read by hand:** the validators judged real model behaviour correctly. Failures were wrong tools, invented filters (e.g. a `tag` that empties `search_notes`), wrong aggregation ("latest" for "peak"), giving up after a transient error, tool calls on no-tool requests, and misreported values (0.78 → "7.8%").
- **Fixes found by the pilot,** applied before any full-set or holdout run:
  1. **F1 log count:** the check now rejects calls with extra filters (`contains`); before, a bogus filter that returned 0 could be reported "correctly" and pass.
  2. **Zero counts in words:** a true count of 0 may be stated as "no / none / zero".
  3. **Diagnosis only:** wrong-argument labelling now diffs each call against the oracle's arguments, including invented optional filters. This never affects success.
- **Replay:** re-executing every recorded pilot call in a fresh environment reproduced all 160 traces exactly (0 result mismatches). Re-scoring under the fixed validators changed no pilot outcome.
- **Task files** were regenerated with identical worlds and ids (new hashes in the manifest), and all 12 quality gates pass again.

*Accepted.*

**D-019 update · 2026-12-23 · Phase 3 windows.**
- **Same procedure as Phase 2.** The only change: the window's jobs are vLLM OpenAI servers bound to 127.0.0.1:8100, released by a flag file. Each is `MAX_S`-bounded.
- **The workstation** drives every rollout through an SSH tunnel; the environment, validation and scoring stay on the CPU.
- **Two windows:** 118 s and 958 s of shared-service downtime. Both restores were verified: health, model list, test inference "4", 20,205 MiB.

*Accepted.*

**D-041 · 2026-12-23 · Phase 3 results (pre-registered comparison, D-037).**
- **Primary:** pooled holdouts (n = 402): base 37.3%, E2 32.1%, −5.2 pp [−9.2, −1.5], McNemar p = 0.011. The template-cluster CI [−13.6, +2.8] includes 0. Dev showed +7.3 pp, so the sign varies by template.
- **Mechanism:** E2 declines more readily. Unnecessary calls on no-tool tasks fall from 33% to 8%, and F2 (ask when information is missing) rises from 11 to 24 of 36. But incorrect refusals on tool tasks rise from 27 to 163 of 966 (F3 27 → 13, E1 33 → 20, B3/D1 holdout templates).
- **Both models:** no dependent-call chaining (C1/C2/C4 0%); 0 recoveries from transient failures; invented optional filters are the main argument error.
- **BFCL v4 multi-turn:** 3.5% vs 4.9% (+1.4 pp, scenario-cluster CI [+0.4, +2.6]); both at the floor.
- **General capability:** GSM8K −7.0 pp (p = 0.016), a real regression from SFT; IFEval and NQ not significant.
- **Negative result for Phase 2's model:** SFT's BFCL gain (+5.4 pp) does not transfer to execution-grounded tasks. There it trades acting for declining.

*Accepted.*

**D-042 · 2026-12-23 · Phase 4 recommendation: conditional GO.**
- **The readiness criteria (D-038) are all met:**
  - 12/12 gates;
  - E2 holdout 32% (≤ 90%);
  - 40% of train tasks mixed under E2 sampling (≥ 25%);
  - 8/8 behaviours separable;
  - general baseline established;
  - 2/2 restores verified.
- **Conditions:**
  1. **Starting checkpoint.** The criteria do not settle it. E2 is not better than base here. Keep E2 as the pre-registered starting point (D-032), and add a base-start control arm with the same reward and budget, so we know whether SFT helps or hurts RL. This needs the user's decision.
  2. **Zero-variance families.** C1, C2, G1 and G6 fail in all 4 samples of every train task, with no variance even in partial-credit components. GRPO will not learn them without a curriculum, more samples per group, or format-level demonstrations. Plan this before training rather than discovering it from a flat curve.
  3. **Regression guard.** Every selected GRPO checkpoint is re-run on the general suite. GSM8K/IFEval below the E2 level is a regression to report.
  4. **Weights.** Reward weights are calibrated on train/dev only. The reward-hacking probes are rerun for every new weighting.
- **Not started:** GRPO.

*Proposed; needs approval.*

## Phase 4

**D-042 update · 2026-12-23 · Approved.** Phase 4 started; Base and E2 stay frozen. All Phase 3 negative results are preserved: E2 is below base on the holdouts, the GSM8K regression stands, and C1, C2, G1, G6 have no learning signal.

**D-043 · 2026-12-23 · Redistribution review of published samples; artifact policy.**
- **What is public:** the 90 rows in `results/P2_manual_review_sample.jsonl` and the 4 generations per Phase 2 run summary. They come from xLAM-60k (CC BY 4.0; the gate asks users to follow the license and cite APIGen; research release), xlam-irrelevance (CC BY 4.0), When2Call (CC BY 4.0) and Glaive v2 (Apache 2.0).
- **Assessment:** all four licenses permit redistribution with attribution. What was missing was the notice.
- **Fix:** `THIRD_PARTY_NOTICES.md` now gives attribution, license and the changes made. History is not rewritten (no force-push).
- **From now on:** no new raw third-party training rows are committed. `scripts/check_artifacts.py` blocks credentials, weights, raw-data paths, files > 10 MB and third-party rows in staged files; it runs before every push. Phase 2's published excerpts are allowlisted by name.

*Accepted.*

**D-044 · 2026-12-23 · Reward configurations and calibration (train + dev only).**
- **R1** = success.
- **R2** = 1.3·success + 0.3·(1 − success)·progress.
  - **Progress items** are derived from the hidden checks: evidence retrievals, expected writes, result-grounded answers, oracle-argument matches without invented optional filters, and use of a value from an earlier tool result.
  - **Items are sets:** a repeated call can satisfy an item at most once.
  - **Success always counts as progress 1,** so alternative valid paths are not penalized.
- **R3** = R2 − 0.3 incorrect refusal − 0.2 unnecessary clarification − 0.05 per invalid call (cap 0.15) − 0.3 unintended state change.
- **Ordering guarantee:** min success 1.15 > max failure 0.3.
- **Calibration, all properties pass** (`results/P4_reward_metrics.json`):
  - success > failure for all three;
  - correct no-tool responses get the full reward;
  - 216 alternative paths are rewarded like the oracle;
  - 534 redundant copies add nothing; 174 retries after an error earn progress (intended);
  - incorrect refusals rank below every failure with progress.
- **Bug found and fixed in calibration:** a repeated call earned the "used a previous result" item. The service id appeared in an earlier result only because the policy had passed it in itself.
- **Signal on E2 T = 1, n = 4 train groups:**

  | | R1 | R2 | R3 |
  |---|---|---|---|
  | Zero-variance groups | 60.0% | 53.8% | 24.0% |

  R3's extra variance in C1/C2/G1/G6 comes from the refusal penalty (some samples refuse, others try and fail), not from chaining or retrying.
- **Training reward:** **R3** (task success dominates; the most complete error signal).
- **Advantage:** **mean-centred, without division by the group std.** Std division inflates all-fail progress differences to ±1.5, as large as a success gap; centring keeps them ≈ 0.15 while the success/failure gap stays ≥ 0.85.
- **No cost or latency** in the reward in Phase 4.

*Accepted.*

**D-045 · 2026-12-23 · Pre-registered pilot criteria and regression thresholds (before any training).**
- **Selection:** dev only. Each arm's checkpoint is selected by dev task success (R1) among its saved steps. Ties go to the earlier step. The pooled holdouts are evaluated once, for the selected checkpoint of each arm.
- **Pilot success, per arm vs its own starting checkpoint, on dev:**
  1. task success ≥ +5 pp;
  2. incorrect refusals reduced;
  3. semantic argument accuracy not lower, and the invented-optional-filter rate not higher;
  4. unnecessary-tool-call rate on no-tool tasks rises by at most 5 pp;
  5. at least one of C1, C2, G1, G6 above 0% on dev (learning in previously unreachable families).
- **Material regression** (selected checkpoint vs its starting checkpoint, same window, paired), any of:
  - GSM8K −3 pp with McNemar p < 0.05;
  - IFEval or NQ-Open −5 pp;
  - BFCL single-turn dev (official scorer, 300) −3 pp;
  - BFCL multi-turn −2 pp.
- **Not evidence of improvement:** rising training reward alone.
- **If the pilot fails:** investigate and report. The reward is not re-tuned against holdout results.

*Accepted.*

**D-046 · 2026-12-23 · GRPO smoke findings and pilot adjustments.**
- **Smoke (window 2, 5 steps each), arms C (Base) and D (E2):** runs end to end. 32 episodes per step; 1.5–2.4 min per step (rollout 22–76 s, reference pass 17 s, update 48–53 s); peak reserved 21.3–22.2 GB of 24 GB; KL ≈ 2–7e-4 per token; finite gradients (norm 0.10–0.24); 1 truncated episode in 320.
- **Old-policy log-probs:** the separate no-grad pass differs from the training forward by up to 0.45 nats on single tokens. The cause is bf16 numerics (a different SDPA path with and without grad), not logic: the mean is small, and the tiny-model fp32 CPU test is exact.
  - **Fix:** with one optimisation pass per batch, the old policy is the current policy, so the loss now uses the training forward, detached, as `lp_old` (ratio exactly 1, as TRL does with one iteration).
  - **Logging:** the no-grad pass is kept as a diagnostic (max and mean deviation).
  - **Still affected:** the reference pass has the same noise floor, so KL ≈ 5e-4 is partly numerical.
- **Learning rate 5e-6 → 2e-5:** at 5e-6, KL stayed at that noise floor for 5 steps, and 40 steps would barely move a LoRA. Recorded as the first deviation from the brief's provisional settings.
- **Generation chunk 32 → 16, `expandable_segments`:** peak memory left only ~1.4 GB of headroom.
- **Arm E (execution SFT, 25 steps, 2 epochs over 200 demos):** validation loss 0.60 → 0.39. The trainer's post-training reload probe (a second model copy with full-vocabulary logits on 4k-token rows) ran out of memory *after* the adapter was saved. The merge was redone on CPU with `scripts/gpu/merge_lora.py` (E merged `1fd963ee…`). Noncritical; logged.
- **Pilot plan:** one window per arm (C, D, F); 40 steps each, checkpoints every 10, each served and evaluated on dev (192 tasks, greedy, the Phase 3 pipeline). The selection rule is D-045.

*Accepted.*

**D-047 · 2026-12-23 · Pilot checkpoint selection on dev (before any holdout evaluation).**
- **Rule (D-045):** highest dev task success among steps 10/20/30/40; ties go to the earlier step. Dev: 192 tasks, greedy, Phase 3 pipeline. References are the Phase 3 window 2 Base/E2 dev runs; same-window references are rerun in window 6.
- **Selected:** C → c040 (54.7%), D → d020 (58.9%), E → E (44.8%, a single checkpoint), F → f030 (52.1%).
- **Dev criteria vs each arm's own start:**

  | arm | start | Δ success (pp) | refusals | semantic args / filter halluc. | unnecessary calls | C1/C2/G1/G6 > 0 |
  |---|---|---|---|---|---|---|
  | C c040 | Base | +10.9 (p 5e-5, cluster CI [3.1, 21.4]) | 3.6 → 6.5% ✗ | 90.5 → 93.8 ✓ / 22.0 → 26.4 ✗ | 66.7 → 66.7 ✓ | ✗ |
  | D d020 | E2 | +7.8 (p 3e-4, [0.5, 18.2]) | 34.5 → 28.6% ✓ | 90.1 → 88.8 ✗ / 19.5 → 23.7 ✗ | 16.7 → 20.8 ✓ | ✗ |
  | E | E2 | −6.3 (p 0.11, [−23.4, 9.4]) | 34.5 → 0% ✓ | 90.1 → 88.7 ✗ / 19.5 → 16.4 ✓ | 16.7 → 83.3 ✗ | G6 2/8 ✓ |
  | F f030 | E | +7.3 (p 0.001, [0.5, 15.1]) | 0 → 1.8% ✗ | 88.7 → 89.5 ✓ / 16.4 → 13.8 ✓ | 83.3 → 70.8 ✓ | C2 1/8 ✓ |

- **Pilot verdict:** no arm meets all five pre-registered criteria. The closest are F (4/5, failing only the refusal criterion because its start already refuses 0%) and C/D (2–3/5).
- **Caveat:** dev also chose among 4 checkpoints, so the selected dev deltas are optimistic. The holdouts are evaluated once (window 6) for these four checkpoints and are not used for any further choice.

*Accepted.*

**D-048 · 2026-12-24 · Window 6 empty-plan incident and safeguards.**
- **What happened:** the first window-6 launch used a plan file that had not been copied to the node. `p2_window.sh` stopped the shared service, found no jobs, and restored it (23 s downtime, verified). The workstation driver then waited about 3 h for a model server that would never start, and was stopped by hand. No results were affected.
- **Fixes:**
  - `p2_window.sh` exits before `window_open` (service untouched) when the plan is missing or has no job lines; tested on the node.
  - `p3_window_local.sh` and `p4_window_train.sh` copy the plan to the node and compare job-line counts before starting.
  - `p3_window_local.sh` stops waiting when the node orchestrator is gone.
  - Make target `p4-deploy` added.
- **Relaunch:** completed normally (3,584 s downtime, verified).

*Accepted.*

**D-049 · 2026-12-24 · Phase 4 results and recommendation.**
- **Final window (w6, once):** all six models in one window, holdouts run once for the D-047 selections. Results: `results/P4_comparison.json`, `reports/P4D_training_results.md`.
- **Pooled holdouts (402):** Base 36.6, E2 32.3, C 37.6, D 38.8, E 30.9, F 33.3.
- **Against each arm's start** (template-cluster CI):
  - C +1.0 [−4.0, +4.8];
  - **D +6.5 [+0.5, +12.9], p < 0.001**;
  - E −1.5;
  - F +2.5 [−1.3, +6.6].
- **Pilot criteria (D-045, dev):** no arm passes all five.
- **Material regression:**
  - E only: BFCL single-turn −24.3 pp and multi-turn −4.3 pp vs E2, caused by over-calling, with irrelevance errors 23 → 78.
  - GRPO arms: none. D's BFCL single-turn −2.3 pp (p 0.016) is inside the threshold, and is noted as a directional drift toward calling.
- **Mechanism:**
  - GRPO-only arms had 0 successful training rollouts on C1/C2/G1/G6, and stayed at 0 in evaluation.
  - Execution SFT made C1/G1/G6 reachable (holdout_id 16–19/24), at the cost of over-calling.
  - C2 was never solved.
- **Decision:** NO-GO for scaling GRPO as configured. No Phase 5 or large-scale training.
- **Recommended follow-up pilot:** a revised execution-SFT set (multi-step/retry + no-tool/irrelevance + replay), gated on BFCL; then GRPO from it, with a reweighted curriculum and two calibrated reward terms. See P4D §7.
- **Preserved:** the Base model and the frozen E2 checkpoint (sha `a682bfe9…`, re-verified on 2026-12-24).

*Proposed; awaiting review.*

**D-050 · 2026-12-24 · Phase 4-E data: balanced demonstrations and a frozen confirmatory set.**
- **Diagnosis** (`reports/P4E_dataset_balance.md`): arm E's over-calling is a composition effect.
  - 91.7% of the original demonstrations open with a tool call; 5.5% are no-tool.
  - 81.5% of supervised tokens are call JSON.
  - 36% of the demonstrations come from the long-chain C1/C2/G1/G6 families.
  - Final answers are validator stubs.
  - Masking and formatting were re-audited and are correct.
- **Balanced set:** three nested 600-row mixtures (10/20/30% no-tool), from training templates only (seed 5201), every row environment-validated.
  - Direct answers are asked with all tools in the prompt.
  - "No suitable tool" demonstrations are capped at 25% of the no-tool set.
  - Stub answers are rewritten to natural answers and re-validated.
- **Confirmatory set:** seed 6101, 402 tasks, sha `df626664…`. Held-out templates, new worlds. Frozen before training and used once after selection. It is partially independent: 161 prompts are identical to Phase 3 holdout prompts, and the templates were evaluated earlier.

*Accepted.*

**D-051 · 2026-12-24 · Reward R4.**
- **Definition:** R4 = R3 − invented/incorrect optional argument (0.05 per call, cap 0.10) − intermediate-id copy (0.15, failed episodes only).
  - The optional-argument term is grounded in the oracle and all alternative paths: explicit defaults are allowed, and free-text optionals are judged by presence only.
  - No refusal penalty on validated successes (fixes R3's G5 quirk).
- **Calibration** (`scripts/p4e_reward_calibration.py`, train + dev only): 13/13 properties and probes pass. Minimum success 1.25, maximum failure 0.3.
- **Agreement:** on Phase 4 dev traces, R4's optional term fires on all 274 episodes the evaluator flags as filter hallucination (plus 114 more), and the id term catches the 16/16 "one call short" C1/G1 failures of f030.
- **Effect on zero-variance groups:** 13.96% → 12.92% (Base) and 11.46% → 10.83% (E2) on the P4-B G = 8 groups.
- Results: `results/P4E_reward_metrics.json`.

*Accepted.*

**D-052 · 2026-12-24 · Pre-registered P4-E selection rules and gates (before any P4-E result).**
- **Balanced-SFT selection (dev, 192 tasks; BFCL single-turn dev 300; GSM8K 200).** References are the Phase 4 window-6 E2 values: success 51.0%, unnecessary-call 16.7%, BFCL single-turn 76.67%, GSM8K 74.5%. A mixture may proceed to GRPO only if:
  1. the dev unnecessary-tool-call rate on no-tool tasks is ≤ 40% (E: 83%; "severe over-calling" = above 40%);
  2. BFCL single-turn dev is ≥ E2 − 3 pp;
  3. there is no GSM8K material regression vs E2 (−3 pp with McNemar p < 0.05).

  Among passing mixtures, the highest dev task success wins; ties go to the lower no-tool share. If none passes, no GRPO is run from balanced SFT. The fallback experiment is GRPO from E2 with R4.
- **GRPO pilot** (`configs/p4e_grpo.yaml`): R4, G = 8, 4 tasks per step, rebalanced curriculum, seed 42.
  - **Smoke:** 5 steps at lr 5e-6. If its KL per token at step 5 is below 1e-3 (the Phase 4 noise floor, D-046), the pilot uses 2e-5; otherwise 5e-6.
  - **Pilot:** 30 steps, saved every 10.
  - **Stop rule:** stop at step 15 if no target-family (C1/C2/G1/G6) rollout has succeeded.
  - **Selection:** dev task success among the saved steps, plus the start checkpoint as step 0. Ties go to the earlier step.
- **Final evaluation:** one window. The selected checkpoints and the frozen Phase 4 references go through the confirmatory set (once), BFCL single-turn and multi-turn, and the general suite. The Phase 4 D-045 regression thresholds apply.

*Accepted.*

**D-053 · 2026-12-24 · Balanced-SFT round 1 fails the BFCL gate; round 2 with Phase 2 replay; fallback GRPO (pre-registered before round-2 results).**
- **Round 1 (window 1, dev):**

  | mixture | dev success | unnecessary calls | BFCL ST vs E2 | GSM8K vs E2 |
  |---|---|---|---|---|
  | mix10 | 57.8% | 33% | −21.3 pp | n.s. |
  | mix20 | 60.4% | 33% | −17.7 pp | n.s. |
  | mix30 | 56.3% | 63% | −17.7 pp | n.s. |

  Original E for comparison: dev success 44.8%, unnecessary calls 83%, BFCL ST −24.3 pp.
  - All three fail the BFCL single-turn gate. mix30 also fails the over-calling gate. No GRPO from round 1.
  - Environment gains are large: mix20 solves C1 6/8 and G6 8/8 on dev, semantic arguments 100%, incorrect refusals 0.
  - The BFCL loss is almost entirely irrelevance errors (72 vs E2's 23): environment-format no-tool demonstrations do not transfer to BFCL's format at any share tried.
- **Round 2:** mix20 + 380 replayed Phase 2 training rows (`scripts/p4e_build_replay.py`), 60 steps.
  - mix20r: replay sampled from E2's own mixture (95% xLAM / 5% When2Call).
  - mix20w: 70% xLAM / 30% When2Call no-tool rows.
  - Same D-052 gates and winner rule. No further SFT rounds in P4-E.
- **Fallback GRPO from E2 with R4,** in the same window: the pre-registered fallback, which is also a reward ablation against Phase 4 arm D (R3).
  - Smoke 5 steps, then a 20-step pilot (the brief's lower bound, set by time), with the D-052 learning-rate and stop rules.
  - Checkpoints ge010 and ge020, selected on dev.

*Accepted.*

**D-054 · 2026-12-24 · Per-episode outputs committed by mistake (505ee33); untracked.**
- **What happened:** commit 505ee33 included 18 per-item P4-E output files under `results/p4e_runs/w1/`, because `.gitignore` covered only `results/p4_runs/`. The files were:
  - environment dev traces (synthetic);
  - BFCL single-turn completions and scorer verdicts (ids, prompt hashes, our model's outputs);
  - general-suite completions (ids and our model's outputs).
- **What was not exposed:** no benchmark prompt or gold answer, no third-party dataset row, no secret and no weight. The same kind of model-output file was published in Phase 1 (`results/p1_runs/`). It still violated the Phase 4 artifact policy (D-043).
- **Fix:** the files are untracked in a follow-up commit. `.gitignore` covers `results/p4e_runs/`. `check_artifacts.py` now blocks any `results/p4*_runs/**/*.jsonl` except training logs.
- **History:** not rewritten (no force-push).

*Accepted.*

**D-055 · 2026-12-24 · Round 2 selects mix20w; fallback GRPO from E2 stops at step 15; GRPO from s20w (window 3).**
- **Round 2 (window 2, dev; `results/p4e_runs/w2/selection.json`):**

  | model | dev success | unnecessary calls | BFCL ST vs E2 | GSM8K vs E2 | C1 / C2 / G1 / G6 | passes |
  |---|---|---|---|---|---|---|
  | s20 (round 1) | 60.4% | 33% | −17.7 pp | n.s. | 6 / 0 / 1 / 8 of 8 | no |
  | s20r | 61.5% | 25% | −10.7 pp (p 2e-6) | +2.5 pp | 7 / 3 / 1 / 8 | no (BFCL) |
  | s20w | 57.3% | 33% | −2.3 pp (p 0.30) | +2.5 pp | 2 / 1 / 1 / 8 | **yes** |

  - s20w is selected under the D-052 rule (the only passer). Dev vs E2: +6.3 pp (McNemar p 0.18, cluster CI [−13.5, +26.6]).
  - Vs E: +12.5 pp (p 0.005).
  - The When2Call share buys back most of the BFCL loss (irrelevance errors), at the cost of some C1 multi-step gains.
  - tools_gsm still calls a tool on 100% of prompts (E2: 16%).
- **Fallback GRPO from E2 with R4:**
  - The smoke KL per token at step 5 was 5.0e-4, so the pilot ran at 2e-5.
  - The pilot stopped at step 15 under the stop rule: 0 target-family successes in 128 rollouts.
  - Dev: ge010 54.7%, ge015 54.2% (vs E2 +3.6 / +3.1 pp, n.s.).
  - Unnecessary calls rose from 17% to 50%; multi-step and recovery both stayed at 0.
  - This replicates the Phase 4 finding (D-046): from E2 the target families give no reward signal, under R4 as under R3.
- **Window 3:** GRPO from s20w under D-052 as registered.
  - Settings: smoke 5 steps at 5e-6; the pilot LR is set by the KL rule; 30 steps, saved every 10; stop rule at step 15.
  - Selection on dev task success among step 0 (s20w), 10, 20 and 30; ties go to the earlier step.
  - Then the single final window (D-052) runs e2, s20w, the selected GRPO step and ge010.
  - s20 and the frozen references (base, d020, e, f030) are env-only.

*Accepted.*

**D-056 · 2026-12-24 · GRPO from s20w: gs030 selected on dev; final-window composition (before any confirmatory result).**
- **Window 3** (`results/p4e_runs/w3/selection.json`):
  - The smoke KL per token at step 5 was 3.0e-4, so the pilot ran at 2e-5.
  - All 30 steps ran. The stop rule did not fire: target families succeeded from stage 2 on.
  - KL per token peaked at 2.0e-3, and peak reserved memory was 13.5 GB.

  | step | dev success | vs s20w (McNemar p, cluster CI) | unnecessary calls | multi-step | C1 / C2 / G1 / G6 | GSM8K |
  |---|---|---|---|---|---|---|
  | 0 (s20w) | 57.3% | — | 33% | 30% | 2 / 1 / 1 / 8 | 77.0% |
  | 10 | 59.4% | +2.1 pp (0.22, [−1.0, +6.8]) | 25% | 28% | 1 / 1 / 1 / 8 | 78.5% |
  | 20 | 59.9% | +2.6 pp (0.33) | 58% | 43% | 7 / 1 / 1 / 8 | 77.5% |
  | 30 | **62.5%** | +5.2 pp (0.10, [−7.3, +17.7]) | 63% | 45% | 8 / 1 / 1 / 8 | 79.0% |

- **Selection:** D-052's rule (highest dev success) selects **gs030**.
  - Its dev unnecessary-call rate (63%, 15 of 24 no-tool dev tasks) exceeds the 40% over-calling line that D-052 set for SFT checkpoints. That line was not registered as a GRPO selection gate, so the rule is applied as written and the over-calling is reported as a regression.
  - **gs010** (best success among steps that stay ≤ 40% unnecessary calls) also goes through the final window. It is a *post-hoc, exploratory* comparison and is not the pre-registered selection.
- **Final window (w4, once):**
  - Full evaluation (dev, confirmatory set, BFCL single-turn dev, BFCL multi-turn, general suite): e2 (start reference), s20w (selected SFT), gs030 (selected GRPO), gs010 (exploratory) and ge010 (fallback GRPO from E2, best saved step on dev).
  - Env-only (dev and confirmatory; general, BFCL ST and BFCL MT from Phase 4 window 6, cross-window): base, s20 (best round-1 SFT, failed the BFCL gate), d020, e and f030.
  - D-045 regression thresholds apply against E2.

*Accepted.*

**D-057 · 2026-12-24 · Phase 4-E outcome and recommendation.**
- **Final window (w4, confirmatory set used once; `results/P4E_comparison.json`):**
  - s20w vs E2: **+26.1 pp** (30.8 → 57.0%, template-cluster CI [+14.0, +38.4], p 4e-20); unseen tools +42.2 pp, unseen families +13.3 pp (CI [−1.6, +31.9]).
  - Multi-step completion 14.8 → 35.2%; failure recovery 0 → 64.9%; incorrect refusals 32.8 → 1.9%; unnecessary calls 0 → 37.5% (original E: 87.5%).
  - **GRPO adds nothing on the confirmatory set:** gs030 vs s20w −0.75 pp [−3.0, +1.0]. Fallback ge010 vs E2: +2.5 pp.
- **Capability (D-045 vs E2):** GSM8K, IFEval, NQ and BFCL single-turn (−2.33 pp) are within thresholds. **BFCL multi-turn regresses materially** for s20w, gs030 and gs010 (−3.75 to −4.12 pp, threshold −2): 68–76% of runs are force-terminated by continued calling. GSM8K-with-tools falls 46 → 0% (tool call on 100% of prompts).
- **Selected checkpoint:** gs030 by the pre-registered rules. s20w is recommended in practice: it is equivalent on every measure and needs one stage fewer, but this preference is post-hoc.
- **Recommendation:**
  - **NO-GO** for further GRPO training or any scale-up under this recipe.
  - Balanced execution SFT is the effective component, but it still over-calls outside the environment format. The next step would be a targeted data fix, *not* more training:
    - no-tool and stop-calling supervision in tool-available single-turn and multi-turn formats;
    - an over-calling gate on GRPO checkpoint selection;
    - more than one seed.
  - Phase 5 was not started.

*Accepted.*

**D-058 · 2026-12-24 · Phase 4-F design, evaluation suites and pre-registered gates (before any P4-F training).**
- **Scope.**
  - Corrective SFT from s20w only. No GRPO, no change of model size, no Phase 5.
  - This is a new exploratory intervention. It does not revise the P4-E selection (gs030 stays the P4-E pre-registered pick; D-057 stands).
- **Root cause found on CPU** (`reports/P4F_root_cause_analysis.md`):
  - s20w's 950 training rows include 380 Phase 2 rows in the BFCL-like prompt condition (Qwen default system prompt, no project system prompt). None of them contains a tool response, so the model never saw "result received → answer" in that condition.
  - All 737 post-response decisions are in the environment format. 87 follow an error, and in 69 of those the identical call is repeated.
  - Replaying s20w's BFCL multi-turn calls through the sidecar shows 1,076 identical re-calls immediately after a *successful* result, against 777 after an error. The harness follows BFCL's official loop (20 steps; the turn ends when no call is decoded), so it is not inventing the repeats.
- **Data (P4F-B):** `scripts/p4f_build_data.py`, seed 8101, 786 validated demonstrations from P3 train templates, assigned 50/50 to two prompt formats:
  - `env`: the environment system prompt;
  - `plain`: no project system prompt, plus 0–6 xLAM-train distractor tools.

  | mixture | content | rows |
  |---|---|---|
  | T1 | invocation only: first assistant action supervised | 786 |
  | T2 | full trajectories | 786 |
  | T3 | T2 + 300 replayed mix20w rows | 1,086 |

  Category A also includes GSM8K *train* worked solutions (110). GSM8K test and the 100 dev items are excluded.
- **Training:** LoRA r16 from s20w, `configs/p4f_sft.yaml`, 60 steps (960 samples) for every mixture. T3 gets a second seed (43).
- **Evaluation suites** (`scripts/p4f_build_eval.py`, frozen before training; `data/manifests/derived/p4f_eval.json`):

  | role | contents |
  |---|---|
  | dev | P3 dev (192) in `env` and in `plain` format; GSM8K-train-with-tools, executed (100); BFCL multi-turn even scenarios (400); BFCL single-turn dev (300); general suite |
  | confirm (once) | new-seed environment set (seed 7101, 402 tasks) in both formats; GSM8K-test-with-tools, executed (250); BFCL multi-turn odd scenarios (400); BFCL single-turn holdout (3,175); general suite |

  The environment confirmatory set reuses the Phase 3 holdout templates (not independently authored), so its results are labelled exploratory.
- **Gates (dev; every one must pass):**
  1. env-format dev task success ≥ s20w − 3 pp;
  2. multi-step completion ≥ s20w − 5 pp;
  3. failure-recovery rate ≥ s20w − 5 pp;
  4. unnecessary tool-call rate ≤ 15% on dev no-tool tasks, pooled over both formats (n = 48);
  5. BFCL MT dev force-termination ≤ 50% of s20w's dev rate (73.75%, so ≤ 36.9%);
  6. BFCL MT dev accuracy ≥ E2 − 2 pp (E2 6.50%, so ≥ 4.50%);
  7. BFCL ST dev ≥ E2 − 3 pp (≥ 73.67%);
  8. GSM8K-with-tools (executed, dev) ≥ 0.8 × E2's accuracy measured in the same window;
  9. no material regression vs s20w on GSM8K (−3 pp, McNemar p < 0.05), IFEval (−5 pp) or NQ-Open (−5 pp).
- **Selection:** among checkpoints that pass every gate, the highest mean dev task success over the two formats wins; ties go to fewer training rows (T1 < T2 < T3).
  - If none passes, the checkpoint passing the most gates, then highest mean dev success, goes to the final window as "best failing", and is reported that way.
  - The final window evaluates the selected checkpoint, the other T3 seed, and the references base, E2, d020, s20w and gs030.
- **Not relaxed after results.**

*Accepted.*

**D-059 · 2026-12-24 · Phase 4-F window-1 dev results and selection (before the final window).**
- Window 1 (gpu-node-1 only): 4 LoRA SFT runs from s20w (T1, T2, T3 seed 42, T3 seed 43; 60 steps, effective batch 16, lr 1e-4; 1,007–1,091 s training each) plus dev evaluation of the candidates and E2/s20w. All 14 plan jobs and 25 workstation jobs returned 0; reload checks: adapter diff 0.0, argmax agreement ≥ 0.987. vLLM downtime 5,812 s; health 200, test inference answered, GPU memory 15 MiB before restore.
- No candidate passes all nine D-058 gates. Gates failed: T1 {3, 4, 7, 9}; T2 {4, 5, 6, 7, 9}; T3 {4, 5, 6, 7}; T3s43 {6, 7}.
- Key dev numbers (env / plain success; unnecessary-call rate on 48 no-tool; BFCL MT dev accuracy / force-term; BFCL ST dev):
  - s20w 57.3 / 47.4; 50.0%; 0.75% / 73.75%; 74.3%.
  - E2 51.0 / 47.9; 43.8%; 6.50% / 2.25%; 76.7%.
  - T3s43 72.9 / 66.2; 14.6%; 3.25% / 21.75%; 68.7%.
  - T3 70.8 / 67.7; 27.1%; 2.50% / 40.0%; 69.3%.
- Seed sensitivity is large: T3 seeds differ by 12.5 pp in unnecessary calls and 18 pp in MT force-termination on identical data.
- Selected under the D-058 rule: **T3s43, as "best failing"** (7/9 gates). The final window evaluates T3s43, T3 (other seed), base, E2, d020, s20w and gs030 on the frozen confirm suites. Gates are recomputed on confirm and reported only; they are not relaxed.

*Accepted.*

**D-060 · 2026-12-24 · Phase 4-F outcome: corrective SFT fixes termination loops but not execution generalization; NO-GO for subsequent GRPO.**
- Final window w2 (gpu-node-1, 3,920 s downtime, restore verified) evaluated T3s43 (selected on dev, "best failing", D-059), T3, s20w, E2, gs030, d020 and base once on the frozen P4-F confirm suites.
- **Improvements (T3s43 vs s20w, confirm):**
  - BFCL MT force-quit 76.0 → 18.0%, accuracy 1.25 → 4.50% (+3.25 pp [+0.75, +6.25], p = 0.002);
  - env repeat-after-success 52.8 → 3.1%;
  - GSM8K-with-tools executed 10.4 → 60.0% (E2 62.8%).
- **Regressions:**
  - env task success −4.2 pp [−14.6, +5.7] (env format) and −6.2 pp (plain, p = 0.005);
  - concentrated on unseen tools (62.2 → 30.0%), with multi-step completion 32.8 → 19.7% and premature termination 12.3 → 26.4%;
  - GSM8K −8.5 pp (p = 0.024, material; seed-dependent, T3 −2.5);
  - BFCL ST −5.0 pp vs E2 (material).
- Unnecessary calls stay at 33.3% (16/48), all on the F2 "required argument missing" template, which is absent from training. The dev improvement on F2 reflected template coverage.
- Confirmatory D-058 gates (reported only, not relaxed): T3s43 passes 3/9 (5, 6, 8), T3 passes 2/9.
- **Interpretation:** the dev split had no unseen-tool tasks and few F2 templates, so dev selection could not detect the loss of generalization. The termination correction shifted the stop boundary earlier instead of making it state-dependent. Seed variance at 60 steps is large (MT force-quit 18 vs 40% on identical data).
- **Decision:** **NO-GO** for GRPO from any P4-F checkpoint. s20w remains the reference execution checkpoint; the P4-E results and the NO-GO (D-057) are unchanged.
- **Prerequisites for a future attempt (not started, need approval):**
  - a dev split that includes unseen-tool and unseen-template tasks;
  - corrective termination data conditioned on task state (stop only when sufficient), including multi-step "continue" negatives for new tools;
  - ≥ 3 seeds.
- **Post-hoc tooling note:** the first run of `p4f_final_compare.py` passed `--pairs` in new:ref order (gate 9 null). It was rerun with ref:new, per `paired(A=ref, B=new)`. No data or thresholds changed.

*Accepted.*

**D-061 · 2026-12-24 · Phase 4-G design, evaluation sets and pre-registered controller gates (before any live controller run).**
- **Scope:** an inference-time invocation controller only. No SFT, no GRPO, no weight changes, no larger model. Frozen references: base, E2, d020, s20w (primary execution model), T3s43 (termination-calibrated comparison).
- **CPU findings that motivate it** (`P4G_root_cause_analysis.md`):
  - after a successful call, s20w answers in 95% of states where the task is complete, but repeats an identical successful call in 48% of states where information is still insufficient;
  - T3s43 instead answers in 45% of insufficient states;
  - **P4-F erratum:** in X2 no model ever calls `convert_timezone`; s20w succeeds via `create_calendar_event`'s native `timezone` argument (29/30), and T3s43 drops that argument (7/30). The X2 loss is an omitted semantic argument, not a failure to continue to an unseen tool.
- **Evaluation sets** (built and frozen before any controller run; `scripts/p4g_build_eval.py`, manifest `data/manifests/derived/p4g_eval.json`):
  - P4-G dev: 192 tasks (sha a1a6cdc8…);
  - P4-G confirm: 288 tasks (sha cf79f3a3…);
  - 12 newly authored families, 4 new tools shown only in P4-G tasks, templates t0/t1 for dev and t2/t3 for confirm, separate seeds;
  - 0 exact, 0 skeleton and 0 near-duplicate overlaps with every earlier training, dev, holdout and confirm corpus (`P4G_dataset_independence_audit.md`).
  
  Shared world fixtures, validators and the single author limit independence: the confirm set is independent at the prompt, template and tool level, not at the authorship level.
- **Controllers:**
  - C0: none;
  - C1: deterministic guard (observable state only);
  - C2: prompt-based judge using the frozen base Qwen2.5-1.5B-Instruct, soft veto, at most 1 objection per turn and 3 per episode;
  - C3: hybrid, C1 plus C2 only on the first call and on answers;
  - C4: C1 plus oracle decisions, a diagnostic upper bound that is not deployable.
  
  All are fixed before the live run. **No tuning:** dev and confirm run in the same window with the same configuration; dev is for diagnostics only.
- **Offline screening** (`P4G_offline_replay.md`), on s20w's P4-F env traces:
  - C1's first intervention is justified in 49/49 episodes, covering 43/43 looping episodes;
  - it would not touch any successful episode;
  - it blocks no oracle-trajectory call across 1,956 tasks.
  
  This justifies a bounded live evaluation.
- **Gates** (P4-G confirm, env format, s20w + controller vs s20w C0, same window, same tasks and budgets):
  1. task success ≥ C0 − 3 pp;
  2. unseen-tool success (tasks requiring one of the 4 new tools) ≥ C0 − 5 pp;
  3. multi-step completion ≥ C0 − 5 pp;
  4. retry recovery ≥ C0 − 5 pp;
  5. executed identical repeats of successful calls (polling tool excluded) per 100 episodes ≤ 50% of C0 (proposed repeats, including blocked ones, reported alongside);
  6. unnecessary-call rate on no-tool tasks < C0 (if C0 is 0: not increased);
  7. premature termination ≤ C0 + 3 pp;
  8. no material external regression: BFCL MT (odd scenarios) accuracy ≥ C0 − 2 pp for C1; GSM8K with tools offered not ≤ −3 pp with p < 0.05.
  
  BFCL ST and GSM8K without tools are unaffected by construction for C1, since no execution loop is involved. C2/C3 are not run on BFCL ST, which is a stated limitation.
- **Reporting:** paired template-clustered CIs and n for every comparison. Overhead (judge calls, tokens, latency, extra generations) is reported separately. C4 is reported as an upper bound only.
- **Not relaxed after confirm results;** a failing controller is reported as a negative result.

*Accepted.*

**D-062 · 2026-12-24 · Phase 4-G outcome: the deterministic guard passes its gates but does not reliably improve task success; prompt-based sufficiency judging fails; NO-GO for GRPO; recommend paper consolidation.**
- **Live window:** gpu-node-1, one window, 2,143 s shared-vLLM downtime, restore verified, 33/33 jobs. s20w was run with controllers C0–C4 and T3s43 with C0 on P4-G dev and confirm (env and plain), P4-F confirm, GSM8K with tools and BFCL MT (C0/C1). No tuning and no training.
- **P4-G confirm, env, vs s20w C0 (20.5%):**
  - **C1 guard** passes **8/8** gates: success +3.8 pp [−4.2, +14.6], p = 0.052; executed repeats 67.7 → 0 per 100 (by construction; proposed 47.2); unnecessary calls 56.9 → 51.4%; premature termination unchanged; BFCL MT force-quit 74 → 26%, accuracy +0.75 [−0.5, +2.25]; overhead −13% latency.
  - **C1 is not robust:** −3.6 pp on P4-G dev (p = 0.039) and 0.0 on P4-F confirm. The mechanism is that a blocked permanent-failure loop runs out of turns (P12), because the "answer now" turn is granted only by the final-turn rule. This design fix is recorded, not applied.
  - **C2 judge** (frozen base 1.5B) passes 5/8 (fails unseen-tool, multi-step and premature termination): −0.3 pp, premature +8.3 pp, +240% latency.
  - **C3 hybrid** passes 6/8 (fails recovery and premature termination): +6.3 pp [−2.8, +17.0], but −3.7 pp on P4-F confirm.
  - **C4 oracle diagnostic:** +9.7 pp [−2.1, +23.3]. This ceiling is modest because most s20w failures on P4-G are argument and first-action errors, not decision errors.
- **Information sufficiency:**
  - the deterministic part is reliably observable (97.7% offline first-intervention precision, 0 necessary calls blocked);
  - the semantic part is not, for the frozen judge: stop/continue 56.7%, objection precision 34% (4% on P4-F confirm), it says CALL 18 times in 1,020 consults;
  - nor for s20w itself: 48% on P4-G vs 85% on P4-F templates.
- **Model ranking depends on the evaluation set:** T3s43 vs s20w is +24.3 pp [+9.4, +39.9] on the independent P4-G confirm and +20.3 on dev, but −4.2 on P4-F confirm. The P4-F NO-GO for T3s43 rested on the less independent set. T3s43's unseen-tool loss there is an omitted semantic argument (D-061 erratum).
- **Two post-hoc analysis fixes**, with no data or threshold change: the BFCL scored-file lookup, and float rounding at the gate-4 threshold (C2 recovery exactly −5.0 pp → pass).
- **Decision:**
  - **NO-GO for GRPO.**
  - Prompt-based controller research with a frozen same-size judge is not justified.
  - The deterministic guard is retained as optional harness hygiene: off by default, and the existing harness default is unchanged.
  - Any further SFT (argument filling, clarification), a larger or trained judge, or Phase 5 needs new approval.
  - Recommend a paper-focused consolidation.

*Accepted.*

**D-063 · 2026-12-24 · Phase 4-H design, frozen evaluation data and pre-registered gates (before any P4-H training).**
- **Scope:** the final planned training experiment. Short LoRA SFT for semantic argument filling, clarification and intermediate-result grounding. No GRPO, no larger model, no Phase 5.
- **P4H-A (CPU, existing traces):** `scripts/p4h_failure_analysis.py` → `results/P4H_failure_analysis.json`.
  - Schema validity is separated from semantic correctness.
  - The P4-G timezone erratum is reproduced: T3s43 omits the `timezone` argument (env 23/30, plain 26/30), and no model calls `convert_timezone`.
- **P4H-B (data):** three disjoint synthetic record domains (`src/environment/p4h_tools.py`), one per data role.
  - Expenses (training only), orders (dev only), support (confirm only).
  - Each has the same five capabilities, with different tool and argument names, enums, id formats, units (minutes / kg / km) and fixtures.
  - 16 families H01–H16 (`src/environment/p4h_families.py`). Matched contrast: one scenario index gives the same world for the complete / missing / obtainable / optional-absent variants.
  - **H1:** 695 demonstrations, 660 train rows. Train sha `afdf687e…`.
  - **H2:** H1 plus 360 replay rows from the P4-F T3 mixture; 1,055 demonstrations, 1,002 train rows. Train sha `2a0613ce…`.
  - The build is byte-reproducible. Assistant-only masking is verified (0 violations: every supervised span ends in `<|im_end|>`, and no system, user or tool text is supervised).
- **P4H-C (evaluation, frozen now):**
  - **Sets:** dev 192 (orders, sha `8c2a3510…`) and confirm 256 (support, sha `527fd75b…`). All gates pass (oracle and alternatives succeed, negatives and the empty answer fail, no leak, oracle satisfies the semantic spec).
  - **Audit** (`results/P4H_independence_audit.json`): 0 exact, 0 near-duplicate and 0 skeleton matches against every earlier corpus, the P4-G sets and the H1/H2 training rows. 0 shared ids or emails between training, dev and confirm.
  - **Limits of independence:** one family logic, one author, the same environment and the same generic validator check types. The claim is transfer of the trained skill types to unseen tools, argument names, units, wordings and fixtures within the same environment, not cross-environment generalization.
  - **Fresh external subsets** (`scripts/p4h_fresh_external.py`, items never used before): GSM8K 200, NQ-Open 200, IFEval 150, and GSM8K-with-tools executed 200 (same questions). BFCL ST holdout, BFCL MT odd, the P4-F confirm and the P4-G confirm are regression checks only.
- **P4H-D (training):** the P4-F LoRA recipe unchanged (r 16, α 32, lr 1e-4 cosine, effective batch 16, 60 steps = 960 samples, eval every 20). Every run starts from T3s43 (H0).
  - Runs: H1 seed 42; H2 seeds 42, 43, 44.
  - H3 (H2 recipe from s20w) is not run: out of budget, so the start-checkpoint question stays open.
  - The final step-60 checkpoint is used for every run. No early stopping, no checkpoint selection, no seed selection.
- **Window (one, `scripts/gpu/plans/p4h_w1.plan`, 18 jobs; workstation jobs `p4h_w1_jobs.txt`, 60):**
  - Order: references served first (H0 = T3s43, s20w, E2, d020, Base), then the four SFT runs, then BFCL ST holdout, then the candidates.
  - Since no decision is taken on dev, dev and confirm runs share the window. Dev is diagnostic only. The controller is disabled for every condition.
- **Primary comparison:** H2 (all three seeds, aggregated) vs H0 on the P4-H confirm set, env format, paired.
  - Seed aggregation: per task, the mean over the three seeds (0, ⅓, ⅔, 1); delta = mean(H2) − H0.
  - CI: 95% bootstrap clustered by template (family × template, 32 clusters).
  - Per-seed paired deltas with McNemar p are also reported.
  - H1 is an ablation (reported, not gated). The plain-format confirm is a secondary check.
- **Gates for H2** (seed mean vs H0, P4-H confirm env unless stated):
  1. Semantic argument accuracy ≥ +5 pp.
  2. Clarification accuracy (mean of clarify recall on H09 and 1 − unnecessary clarification on full-information tool tasks):
     - if H0's P4-H **dev** clarification accuracy (same window, measured before training) is < 0.85, require ≥ +5 pp;
     - otherwise require ≥ −3 pp.
  3. End-to-end task success ≥ +5 pp.
  4. Unseen-tool success (tool-requiring confirm tasks; every domain tool is unseen) ≥ −5 pp.
  5. Multi-step completion (confirm multi-step tasks) ≥ −5 pp.
  6. Retry recovery (P4-F confirm env recovery rate, as in D-061) ≥ −5 pp.
  7. Unnecessary tool calls: no-tool confirm tasks (H13) with any call ≤ +5 pp, and the P4-F pooled unnecessary-call metric ≤ +5 pp.
  8. Premature termination (P4-F `env_termination` on the confirm tool tasks) ≤ +3 pp.
  9. BFCL ST holdout ≥ H0 − 1.5 pp.
     - "Within 3 pp of E2" (E2 75.21, P4-F window) is reported but is not feasible as a gate, because H0 is already 5.0 pp below E2.
  10. BFCL MT odd: accuracy ≥ E2 − 2 pp (E2 3.50, P4-F window) and ≥ H0 − 2 pp.
  11. Fresh GSM8K with tools, executed: ≥ H0 − 5 pp (preserve T3s43's recovered capability).
  12. Fresh GSM8K (no tools) ≥ H0 − 3 pp; fresh IFEval and NQ-Open ≥ H0 − 5 pp (the D-045 materiality thresholds).
- **Decision rules:**
  - H2 **passes** if every gate holds on the seed mean.
  - An improvement on gate 1 or 3 is **supported** only if, in addition, the clustered CI excludes 0 and all three seeds have a delta > 0.
  - Seed **stability**: same sign on gates 1 and 3 in all three seeds, and seed SD ≤ 3 pp.
  - A nonsignificant regression is not read as equivalence.
  - Thresholds are not changed after the confirm results are seen. Failing gates are reported as a valid negative result.

*Accepted.*

**D-064 · 2026-12-24 · Amendment to D-063 before any P4-H candidate exists: add H3 (H2 recipe from s20w) as a secondary arm.**
- **Correction:** D-063 left H3 out "for budget". That rested on a wrong elapsed-time estimate. The window started 22 min into the 8-hour budget.
- **Timing:** this amendment is committed while window 1 is still serving the references. No H1/H2 checkpoint exists yet, and no candidate result has been seen.
- **H3 run:** H2 data and the D-063 recipe unchanged, seed 42, started from s20w (`ckpt/p4e/S20w/merged`). It runs in a second window (`p4h_w2.plan`) after window 1, with the same workstation suites as the window-1 candidates.
- **Status:** H3 is secondary and exploratory, with a single seed (no stability claim).
- **Reporting:** H3 is compared with s20w (its start point) and with H2 using the same metrics. The D-063 gates are reported for H3 vs s20w descriptively.
- **Role:** H3 answers whether the P4-H recipe's effect depends on the starting checkpoint. It does not replace H2 as the primary candidate, and nothing about H2 is re-selected.

*Accepted.*

**D-065 · 2026-12-24 · Research roadmap reset: three papers; Paper 1 = specialized tool routing; Phases 0–4H archived as historical research.**
- **Approval:** the user approved a revised direction with three papers:
  1. specialized tool routing (whether to call, NO_CALL, which Tool ID, unseen tools, accuracy, scalability, latency, cost);
  2. routing post-training (Base vs SFT vs GRPO);
  3. online continual learning for routing.
- **Scope now:** only Paper 1 is authorized for new experiments. No new SFT or GRPO training, and no Paper 2 or Paper 3 work without approval.
- **Archived:** Phases 0–4H (agent execution: argument filling, multi-step execution, retry recovery, termination calibration, controllers).
  - They are preserved unchanged as historical research outside the Paper 1 scope. No artifact is deleted and Git history is not rewritten.
  - Their code stays reproducible and their tests keep running.
- **Phase 4-H at the moment of the reset:**
  - window 1 was complete (H1, H2 × 3 seeds, references);
  - window 2 (H3, pre-registered in D-064) was mid-training. It is allowed to finish and restore the shared service rather than being killed mid-write.
  - Phase 4-H is then concluded with one results record (D-067) and no further work.
- **Router boundary (Paper 1):**
  - **Input:** the user request plus the candidate tools (Tool ID, name, description).
  - **Output:** exactly `NO_CALL` or one candidate Tool ID.
  - **Excluded from the router and its primary score:** argument filling, prompt generation, execution, answer generation, multi-step execution, retry and online learning.
- **Workspace:** `paper1-tool-routing/` (`routing/` package, `scripts/`); tests in `tests/test_paper1_*.py`.

*Accepted.*

**D-066 · 2026-12-24 · Paper 1 benchmark frozen; evaluation protocol registered before any configuration selection or confirm evaluation.**
- **Data** (`paper1-tool-routing/scripts/p1a_convert_audit.py`, `p1b_build.py`):
  - **Sources:** xLAM-60k, xLAM-irrelevance, When2Call (train and test), Glaive v2 no-tool, BFCL v4 single-turn, and the project's synthetic environment.
  - **Pool:** standardized single-decision routing records. Multi-tool, clarification, ambiguous and contaminated rows are categorized and excluded.
  - **Tool groups** by name hash: seen 70% / unseen 15% / **Paper 2 reserved 15%**. Reserved tools never appear in any Paper 1 file and are never embedded.
  - **Request splits** by entity-normalised skeleton. Eval rows that are near-duplicates (Jaccard ≥ 0.6) of any train-region request are dropped (955).
  - **Paper 2 reservation:** 10,327 pool rows, recorded by pid (sha `db2bedb1…`).
- **Frozen files:**

  | File | n | sha256 |
  |---|---:|---|
  | train | 8,400 | `5066f16a…` |
  | dev | 2,400 | `347c98a2…` |
  | confirm | 5,600 | `46803f49…` |

  - **Tracks:** seen, unseen_tool, unseen_family, hard, and scale (K = 5 / 10 / 20 / 50 / 100, nested).
  - **Candidates:** Tool IDs randomized per item, order shuffled, and distractors validated against the gold tool.
- **Audit** (`p1b_audit.py`):
  - **Overlap:** 0 exact and 0 skeleton overlap train / dev / confirm; 0 duplicate requests; 0 unseen-track tools in train; 0 reserved tools anywhere.
  - **Known lexical shortcut on the standard tracks:** the gold tool is the top lexical match in 93–96% of items. The hard track (66–69%) and the unseen-family track are the discriminating tracks.
  - **Contamination for historical checkpoints:** xLAM / When2Call-train eval requests were in earlier SFT data (E2, s20w, T3s43), so those checkpoints are historical references only. The frozen base and 7B models were not trained on any of it.
- **Protocol:**
  - **Primary metric:** joint routing accuracy, with the mutually exclusive outcomes reported.
  - **Dev use:** every tunable choice is fixed on dev only and confirm is scored once:
    - the NO_CALL thresholds of keyword / BM25 / embedding / supervised routers;
    - the few-shot demonstrations (3 fixed training items, seed 7);
    - the prompt (one fixed routing instruction, no prompt search).
  - **CIs:** Wilson for proportions; paired bootstrap / McNemar between methods on the same items.
  - **Supervised reference:** pairwise logistic regression trained on the train split (seen tools only), labelled as supervised (not zero-shot).
  - **Historical references:** Base / E2 / T3s43 in the native tool-calling format, mapped by candidate name. These are references only, with the contamination flag.
  - **7B model:** frozen Qwen2.5-7B-Instruct is queried through the already-running shared service (read-only use; max context 4,096, so K = 50/100 prompts that do not fit are reported as skipped).
- **Robustness (confirm seen + unseen_tool items, paired):**
  - description removed or truncated to 8 words;
  - semantic / sequential Tool IDs;
  - gold first or last;
  - K scaling on the scale track;
  - BM25 / embedding top-5 / top-10 retrieval filtering of K = 100 items (candidate recall plus final accuracy).

*Accepted.*

**D-067 · 2026-12-24 · Phase 4-H outcome (closeout; archived under D-065).**
- **Primary result, H2 vs H0 (T3s43), P4-H confirm (unseen support domain, 256 tasks), three-seed mean:**

  | Measure | Δ (pp) | 95% CI |
  |---|---:|---|
  | Success | +32.2 | [+17.6, +47.1] |
  | Semantic-argument accuracy | +32.9 | [+17.7, +49.3] |

  - All seeds are positive. Seed SD is 4.5 / 4.1 pp, above the registered 3 pp, so the result is not "stable".
- **Gates:** 11 of 12 pass. **Gate 2 (clarification) fails as registered**, so H2 does not pass D-063.
- **Post-hoc clarification correction** (validator-consistent detector, found after the results): +10.4 pp with seeds +25 / +18.75 / −12.5. It is reported, but it does not change the verdict.
- **Transfer to other task logic** is small and uncertain:
  - P4-F confirm +3.5 [−1.6, +8.7];
  - P4-G confirm +3.5 [−8.1, +15.6];
  - P4-G clarification falls in 2 of 3 seeds.
- **Capability:** no material drift vs H0 on fresh GSM8K / IFEval / NQ, fresh GSM8K-with-tools, BFCL ST and BFCL MT.
- **H1 (no replay):** GSM8K-with-tools −9.0 pp and BFCL ST −2.2 pp, so replay matters.
- **H3 (from s20w):** about H2 in-domain (+3.0 [−4.0, +10.7]), with GSM8K-with-tools 20 pp lower.
- **GPU:** 2 windows; downtime 8,266 s + 1,858 s; every restore verified.
- **Decision:** Phase 4-H is concluded. No further agent-execution training. The line is archived (D-065).

*Accepted.*

**D-068 · 2026-12-24 · Paper 1 initial results (P1-A to P1-D) and disclosed deviations.**
- **Best uncontaminated router:** frozen Qwen2.5-7B-Instruct, zero-shot routing prompt.
  - Confirm joint accuracy **83.4% [82.2, 84.5]** (dev 83.3%), +5.9 pp vs BM25 [+4.6, +7.3].
  - NO_CALL accuracy 84.8%.
- **Best CPU method:** BM25, 77.5%.
- **Frozen 1.5B:** routing prompt 67.6%; native tool-calling format 76.4% (≈ BM25, p = 0.21), the best method on the hard track (77.8%).
- **1.5B error profile:** over-calling (NO_CALL accuracy 43%), a 37-pp position swing, −11 pp without descriptions.
- **Scale:** every router degrades from K = 5 to K = 100 (7B 83.7 → 62.7). BM25 top-5 retrieval → 7B recovers 75.0% at K = 100.
- **Historical SFT checkpoints** (E2 / T3s43, native) reach 84.0% but are contaminated on xLAM-derived tracks. They are references only and motivate Paper 2.
- **Deviations:**
  1. The supervised reference was redesigned (single- to two-stage) after its first confirm score had been printed. This is post-hoc, disclosed, and it is not a headline method.
  2. GPU window 1 aborted on a client URL bug and was rerun as 1b. The rerun plan lacked a `# requires:` line, so the required-file check was skipped.
  3. The 7B few-shot and robustness suites were not run, to limit load on the shared service.
- **GPU:** downtime 398 s (aborted) + 2,713 s; every restore verified; the 7B used the live shared service (no downtime).
- **Scope:** no SFT or GRPO was run, and Paper 2 / Paper 3 are not started.

*Accepted.*

**D-069 · 2026-12-25 · P1-E0: fresh evaluation sets, label-quality rules and sealed confirmation (before any P1-E method is run).**
- **Why:** the P1-B confirm set was inspected in P1-C / P1-D. From now on it is a **historical benchmark and regression set** only. It is not changed, and no P1-E method is selected on it.
- **Fresh sets** (`paper1-tool-routing/scripts/p1e_build.py`, freeze record `data/manifests/derived/paper1e_bench.json`):

  | Set | Items | sha256 prefix |
  |---|---:|---|
  | dev | 1,437 | 285af5a0 |
  | confirm | 2,908 | 7f157a73 |
  | cross-domain dev (calendar, inventory) | 100 | 9d4d8a7c |
  | cross-domain confirm (cloud monitoring, document retrieval, customer support, data analytics) | 200 | 9a2daf90 |

  - **Independence:** 0 shared skeletons dev–confirm; 0 skeletons, pids or near duplicates (trigram Jaccard ≥ 0.6) shared with any P1-B split; 0 Paper 2 reserved rows.
  - **Tracks:**
    - core, the primary composite: std, nc_irrelevant, nc_removed, similar, lex_low, family;
    - provisional, reported separately: nc_near_miss, lex_trap, equiv;
    - also: scale, ambiguous, cross-domain.
  - **Label checks:**
    - a gold-removed NO_CALL is kept only if no remaining candidate could satisfy the request (heuristic `could_satisfy`); otherwise the item goes to `ambiguous`;
    - equivalent tools are all accepted.
  - **Human audit:** a 150-item stratified packet is prepared (local, gitignored). **No human labels exist**, so label-dependent findings are provisional.
- **Correction to P1-B (found while building P1-E0):**
  - **The leak:** the P1-B unseen-family track used original candidate sets that contain tool names from the Paper 2 tool group: 278 dev / 664 confirm items, 53 / 120 of them with such a gold tool. P1-B claimed that never happened.
  - **Kept as is:** the P1-B results are left unchanged and remain valid as routing measurements.
  - **For Paper 2:** the Paper 2 reservation must treat BFCL / When2Call-test / environment tool names that appear in P1-B items as exposed. The 10,327 reserved pool rows were never used.
  - **Fresh sets:** they exclude every row with a reserved-group tool.
- **Collection before the freeze, analysis after:**
  - **One run:** LLM outputs for dev and confirm are collected in one GPU window, to keep downtime short.
  - **Sealing:** confirm outputs are written to `sealed/` with their sha256 recorded when they are collected.
  - **Analysis order:** the analysis reads only dev until the selection rules, thresholds, gates and statistics are frozen in D-070; then confirm is analysed once.
- **Pre-declared method families (no training):**
  - LLM prompt conditions R_id, R_id_nc, R_id_pn, R_name, RJ_name, N_name, N_id, N_name_nc (`routing/conditions.py`);
  - each with unconstrained greedy and forced-choice decoding, plus first-token P(call);
  - BM25 / embedding thresholds and margins;
  - two-stage gates;
  - retrieval → LLM and confidence-gated hybrids with 1.5B / 7B fallback.

*Accepted.*

**D-070 · 2026-12-25 · P1-E protocol freeze: selection rules, gates and statistics, fixed on dev before the sealed confirmation outputs are read.**
- **Freeze record:** `results/P1E_protocol_freeze.json` (01:23 UTC). It holds:
  - data hashes;
  - sha256 of all 24 sealed confirm output files (1.5B window, 7B shared service, CPU);
  - analysis-code hashes;
  - every dev-fitted threshold and gate;
  - the selections below.
- **Confirm analysis guard:** `p1e_analyze.py --split confirm` refuses to run if a sealed hash changed or if the dev-derived selections differ from the frozen ones.
- **Amendments recorded before unsealing (dev only):**
  1. **Lexical shortcut:** the fresh sets do not remove it. BM25 top-1 equals the gold in 92–98% of std / similar / lex_trap dev tool items; only cross-domain (50%) and lex_low (78%) are lexically hard.
     - **Cause:** the label-safety rule removes lexically competitive distractors.
     - **Consequence:** lex_trap is reinterpreted as "lexically near" (provisional). A **lexically-hard stratum** is added: core tool items whose gold is not BM25's top-1, plus NO_CALL items whose top BM25 score passes the dev BM25 threshold. It serves LLM-vs-LLM comparisons only.
  2. **The LR call gates** (8 parameters) are scored on dev by 5-fold cross-fitting.
- **Selection rules** (implemented in `p1e_freeze.py`):
  - **E1:** the 1.5B method with the highest dev core joint accuracy whose dev tool-call recall and correct-tool accuracy are each ≥ the baseline − 2 pp.
    - **Primary baseline:** the stronger original 1.5B interface, native greedy (dev 78.1%). Routing greedy (72.6%) is the secondary baseline.
    - **Selected:** `N_name_nc:thr_rc`, native template + explicit NO_CALL instruction + recall-constrained P(call) threshold 0.875 (value from the freeze record, which is authoritative).
    - **Dev:** 87.0%, NO_CALL 74.0%, recall −0.9 pp, correct tool −1.9 pp.
  - **E3:** the highest dev rotation joint accuracy with ≤ 5 prompts per request, a gap ≤ 40% of the baseline's, and average accuracy ≥ baseline − 1 pp.
    - **Baseline:** routing greedy (dev gap 32 pp).
    - **Selected:** 5-permutation majority vote of the thresholded routing router (`R_id:thr:vote5`): dev gap 2 pp, average tool accuracy 89.1% vs 78.2%, 5 prompts / 10 requests per routing.
    - **Single-prompt alternative (reported):** native thresholded (`N_name:thr`).
  - **E4:**
    - **H_acc:** the highest dev accuracy with ≤ 50% 7B use.
      - **Selected:** BM25 gate (direct top-1 if the BM25 top score ≥ 9.87, otherwise escalate) → 1.5B native + NO_CALL instruction, accepted if max(P(call), 1 − P(call)) ≥ 0.99 → otherwise 7B.
      - **Dev:** 91.8% vs 7B 87.5%; 7B use 25%.
    - **H_cost (reported):** the cheapest configuration within 1 pp of the dev 7B.
    - **H_no7b (reported):** the best BM25 gate → 1.5B configuration.
- **Gates on the confirm core composite** (targets set from the dev results above; they are not relaxed later):
  - **G1 (vs native greedy):**
    - (a) call-on-NO_CALL rate −15 pp or more, with the NO_CALL-accuracy CI above 0;
    - (b) joint +3 pp or more, with the CI lower bound above 0;
    - (c) tool-call recall drop ≤ 3 pp;
    - (d) correct-tool accuracy drop ≤ 3 pp.
  - **G2 (vs routing greedy, rotation items):**
    - (a) first–last gap −50% or more, with the paired CI excluding 0;
    - (b) average tool accuracy non-inferior (CI lower bound > −2 pp);
    - (c) cost reported.
  - **G3 (H_acc vs 7B):**
    - (a) non-inferior (CI lower bound > −2 pp);
    - (b) 7B use ≤ 50%;
    - (c) illustrative cost below the 7B alone;
    - (d) NO_CALL accuracy ≥ 7B − 5 pp;
    - (e) cross-domain joint ≥ 7B − 5 pp.
  - **Dev preview:** G1 and G2 pass; G3 fails (d) on dev (NO_CALL 83.9 vs 93.2%).
- **Statistics:**
  - paired cluster bootstrap (4,000 resamples, 95% percentile CI; clusters = source row, or base request for rotations);
  - exact McNemar as secondary;
  - Wilson CIs for single proportions;
  - the three gates are separate pre-specified hypotheses, with no multiplicity adjustment.

*Accepted.*

**D-071 · 2026-12-25 · P1-E outcome (confirm analysed once, after D-070; selections re-derived exactly; sealed hashes verified).**
- **Confirm core composite** (1,491 requests, K = 10):

  | Router | Joint accuracy |
  |---|---:|
  | Hybrid H_acc | **89.6** [88.0, 91.1] |
  | BM25 top-3 → 7B (ungated, descriptive) | 88.5 |
  | Frozen 7B | 85.9 |
  | 1.5B calibrated (E1) | 83.4 |
  | BM25 | 79.3 |
  | 1.5B native greedy | 76.8 |
  | 1.5B routing greedy | 68.3 |

- **G1 (NO_CALL calibration): FAIL.**
  - NO_CALL accuracy +33.2 pp, joint +6.6 [+4.4, +8.7], recall −2.5 pp;
  - but correct-tool accuracy −3.2 pp against a 3-pp limit;
  - vs the P1-C routing prompt all criteria pass (+15.0 pp).
- **G2 (position): PASS.** The 5-permutation vote cuts the first–last gap 42.0 → 0.8 pp and raises average tool accuracy by 7.6 [+5.6, +9.6] pp, at 5 prompts per decision.
- **G3 (hybrid vs 7B): FAIL.**
  - superior on joint accuracy (+3.8 [+2.0, +5.4]), with 7B use 25.9% and cost −55%;
  - cross-domain within tolerance (81.5 vs 82.0);
  - but NO_CALL 75.8 vs 88.0.
- **Mechanism (E2):**
  - the native-format gain (+8.5 pp) is explained by tool-name identifiers (+10.7 pp in the routing prompt);
  - schema (−1.1) and chat template (−1.2) are n.s.;
  - native with opaque IDs −20.3 pp.
- **Cross-domain (synthetic):** BM25 51.5%; 7B 82.0%; the best 1.5B variants 76.5–77.5%.
- **Regression on P1-B:** the P1-C pipeline is reproduced exactly (identical accuracy), so the previously reported results are unchanged.
- **Label screen:** 1.7% of core items flagged by model agreement. No human labels.
- **GPU:** one window, downtime 2,218 s, restore verified; 7B read-only at ≤ 6 workers for about 28 min; gpu-node-2 untouched; no training.
- **Decision:** **CONDITIONAL GO** for Paper 1 manuscript preparation.
  - **Conditions:** (1) human audit of the 150-item packet and a re-score; (2) replication of E1–E3 on a second frozen model family.
  - **Scope:** no new training, and Paper 2 / Paper 3 are not started.
- **Corrections disclosed:**
  - D-070 text transcription error (threshold 0.875);
  - P1-E0 report arithmetic (core composite 1,491, not 1,391);
  - the P1-B family-track reservation leak (D-069).

*Accepted.*

**D-072 · 2026-12-25 · Naming migration: one preparatory stage (Baseline) and two papers.**
- **New names:**

  | Old name | New name |
  |---|---|
  | Paper 1 (specialized tool routing) | **Baseline — Tool Routing Baseline** (complete, preparatory, not a standalone paper; not extended) |
  | Paper 2 (post-training) | **Paper 1 — Tool Routing Post-Training with SFT and GRPO** (active) |
  | Paper 3 | **Paper 2 — Online Continual Learning for Tool Routing** (planned, not started) |
  | Phases 0–4H | **Historical Agent Execution Research** (archived) |

- **What was kept unchanged:**
  - **Physical layout and identifiers:** no files, experiment IDs (P1-A … P1-E5, P0 … P4H), hashes, decision records or Git history were changed or moved.
  - **The Baseline code stays in `paper1-tool-routing/`.** The D-070 freeze pins its code hashes by path, and scripts derive the repository root from their location.
- **What was added:**
  - index directories: `baseline/`, `paper1-post-training/`, `paper2-online-continual-learning/`, `archive/historical-agent-execution/`;
  - `REPOSITORY_INDEX.md` and `reports/MIGRATION_MAP.md`;
  - status banners on the former Paper 1 drafts and on the agent-execution paper drafts.
- **Archived:** the unfinished `PROJECT_FINAL_EVIDENCE.md` draft is moved to the archive and marked INCOMPLETE.
- **The former "Paper 2 reservation" is treated as partially exposed** (D-069). The new Paper 1 evaluation partition is rebuilt independently (D-073).
- **New Paper 1 identifiers:** PT-A to PT-E.

*Accepted.*

**D-073 · 2026-12-25 · Paper 1 (post-training): independent data partition and pre-registered protocol, before any training.**
- **Data (PT-A):** `pt_bench` v1 (seed 41001; `data/manifests/derived/pt_bench.json`).

  | Split | Items | sha256 prefix |
  |---|---:|---|
  | train_sft | 8,000 | 7ddc29f4 |
  | train_grpo | 3,000 | 56ba691d |
  | dev | 837 | 070e20e6 |
  | test | 2,400 | cf5cadb7 |

  - **Tools:** training uses seen-group tools only. Unseen test tools come from the reserved group minus the 11 names exposed in Baseline files.
  - **Test rows** come from the former reservation only.
  - **Independence:** 0 template or exact overlap with train, dev or Baseline evaluation; 0 near duplicates; 0 tool-name leakage.
  - **Functional aliases** (184 / 600 unseen test golds) are tagged.
  - **Hard track:** BM25 top-1 equals the gold only 19% of the time; its labels are provisional.
  - **No human labels.**
- **Protocol (PT-B):** `reports/PT_evaluation_protocol.md`.
  - **Arms:** A base, B LoRA SFT (500 × 16), C GRPO from base (pilot, 150 × 64 rollouts), D GRPO from the selected SFT.
  - **Reward:** 1 for a correct decision, 0 otherwise.
  - **Representation:** R_id vs R_name, chosen on dev from the frozen base; tie → R_id.
  - **Checkpoint selection:** dev joint accuracy; tie → earliest.
  - **Test:** sealed at collection.
  - **Success criteria:** S1 (B − A ≥ 5 pp, CI > 0, no collapse, invalid ≤ 2%); S2 (C − A > 0); S3 (D − B > 0); S4 (no unseen-tool / family degradation, CI lower > −3 pp).
  - **Statistics:** Holm across S1–S3.
- **Configurations:** `paper1-post-training/configs/pt_sft.yaml` and `pt_grpo.yaml` are frozen as committed with this decision.
- **Compute:** one GPU window on gpu-node-1, following the established procedure.

*Accepted.*

**D-074 · 2026-12-25 · Paper 1 window 1 completed; dev-only selections, recorded before any test output is read.**
- **Window:** one GPU window on gpu-node-1; downtime 6,139 s; restore verified (health 200 after 30 s, `/v1/models` serves the 7B, test inference answered).
- **Representation** (frozen-base dev joint, all 837 items): R_name 80.9% vs R_id 67.5% → **R_name** for all arms.
- **SFT** (LoRA, 500 steps × 16, 1,253 s, peak 23.9 GB): dev joint 91.9 / 91.5 / 92.5 / **93.0** at steps 125–500 → step 500 selected.
- **GRPO from base (C):** 150 steps, 9,600 rollouts, 2,188 s. Dev 85.1 / 87.5 / **88.1** at 50 / 100 / 150 → step 150 selected (still rising).
- **GRPO from SFT (D):** dev **93.3** / 93.0 / 93.0 → step 50 selected.
  - **Signal was near zero:** 7.2–7.3 of 8 groups had zero reward variance on every step, and KL stayed ≤ 0.004 per token.
- **Test inference:** done for base (both representations), SFT, C and D, and sealed (sha256 in `results/pt_runs/w1/sealed/SEALED.json`); not analysed.
- **7B reference:** collected on the shared service before the window (test sealed).

*Accepted.*

**D-075 · 2026-12-25 · Paper 1 window 2 pre-registration (from dev and training logs only; no test result has been read).**
- **Motivation:**
  - **Arm C:** dev accuracy was still rising at the end of the 150-step pilot.
  - **Arm D:** received almost no GRPO signal, because the SFT policy solves about 90% of training groups perfectly (zero variance).
- **C-ext:** resume run C from step 150 to step 300 with the identical config (resumed optimizer state, same prompt order). Checkpoints 200 / 250 / 300; the selection among 150–300 uses the D-073 dev rule.
- **D2:** GRPO from the selected SFT checkpoint on an **offline difficulty-filtered** prompt pool.
  - **Filter:** keep training prompts where n = 8 samples of the SFT policy at T = 1 are neither all correct nor all wrong, scored by the unchanged reward.
  - **Everything else:** the same config, reward and 150-step budget; checkpoints 50 / 100 / 150; dev rule.
  - **Scope:** only training prompts are filtered.
- **Reporting:** both are **secondary, pre-registered arms**:
  - S2b: C-ext − A > 0, CI lower bound > 0;
  - S3b: D2 − B > 0, CI lower bound > 0.

  They are outside the Holm family of S1–S3, and the window-1 arms C and D remain the registered S2 / S3 tests.
- **Freeze:** after window 2, the freeze (`results/PT_protocol_freeze.json`) records every selection; then test is analysed once.

*Accepted.*

**D-076 · 2026-12-25 · Paper 1 first-cycle outcome (test analysed once, after the freeze `results/PT_protocol_freeze.json`; sealed hashes and selections verified).**
- **Test primary composite** (2,000 items; R_name; greedy):

  | Arm | Joint accuracy | 95% CI |
  |---|---:|---|
  | A base | 85.5 | [83.8, 86.9] |
  | B SFT | **95.2** | [94.2, 96.1] |
  | C GRPO from base (150 steps) | 91.1 | [89.8, 92.3] |
  | D SFT → GRPO | 95.1 | [94.0, 95.9] |
  | C-ext (300 steps; secondary) | 92.3 | |
  | D2 (filtered pool; secondary) | 95.2 | |
  | frozen 7B | 93.6 | |

- **S1 PASS:** +9.75 pp [+8.25, +11.25]; no collapse; invalid 0.15%.
- **S2 PASS:** +5.65 [+4.55, +6.75].
- **S3 FAIL:** −0.15 [−0.50, +0.15]; Holm p = 0.55.
- **S4 PASS for B and C** (unseen tools +5.7 / +4.5; unseen families +11.75 / +5.75).
- **S2b pass** (+6.85); **S3b fail** (0.0).
- **Descriptive:** SFT exceeds the frozen 7B by +1.55 [+0.55, +2.50]. Base inference-time calibration adds only +0.4 pp.
- **Diagnosis of S3:** the SFT policy solves 87% of training prompts in all 8 samples (zero-variance GRPO groups). Difficulty filtering restores signal but not test gains.
- **Compute:** windows 1 / 2, downtime 6,139 s / 4,724 s, both restores verified; ≈ 2.8 GPU-hours of training; peak 23.9 GB, ≤ 77 °C.
- **Decision:**
  - **Adopted:** SFT is the reference recipe for Paper 1.
  - **Pilots, not conclusions:** GRPO results are single-seed pilots.
  - **Next:** seeds and longer GRPO from base under the same frozen protocol. Any reward change needs a new pre-registration.
- **Scope:** Paper 2 is not started.

*Accepted.*

**D-077 · 2026-12-25 · Paper 1 window 3: descriptive secondary metrics (protocol §4; no gate, no selection).**
- **Window:** one short window; downtime 207 s; restore verified.
- **Candidate order:** on test seen / unseen-tool items with the gold moved first vs last:

  | Arm | Gap, seen (pp) | Gap, unseen (pp) |
  |---|---:|---:|
  | Base (R_name) | +21.0 | +22.8 |
  | SFT | −0.6 | −0.8 (CIs include 0) |
  | GRPO-C, 150 / 300 steps | +8.2 / +5.4 | +7.3 / +6.2 |

- **Single-stream P50:** base 77 ms; LoRA adapters 83–85 ms (unmerged serving overhead).
- **Results:** `results/PT_secondary_position_latency.json`.

*Accepted.*

**D-078 · 2026-12-25 · Paper 1 replication session: protocol and integrity (PT-R1), committed before any replication training.**
- **Integrity (verified, `results/PT_R1_integrity.json`):**
  - the frozen splits and training inputs match their sha256 on the workstation and the node;
  - the frozen splits rebuilt from scratch are byte-identical;
  - the 9 sealed test outputs are unchanged;
  - the 18 served checkpoints match their recorded hashes;
  - the test analysis re-run reproduces `PT_comparison.json` exactly.
- **Opened test (2,400):** used only for regression, seed replication and fixed-list descriptive curves. Never used for selection.
- **Fresh sealed `confirm` split:**
  - 1,688 items, seed 41002, sha256 `b0f05dbd`;
  - drawn from rows the frozen pipeline left unused, with no pid, skeleton, text or near-duplicate overlap with train, dev or test;
  - unseen families: 88 items, a documented shortfall;
  - 334 rows come from the training region but were never trained on (recorded per item).
- **Pre-registered:**
  - Q1–Q5: Holm family on confirm;
  - Q6: D − SFT equivalence, ±1 pp TOST;
  - G1–G3: Granite family;
  - the PT-R4 rule: resume to 400; continue to 500 only if dev gain ≥ 0.5 pp and stability holds; cap 500.
  - Details: `reports/PT_R1_replication_protocol.md`.
- **Second family:**
  - Llama 3.2 3B is gated with no access on this account (HTTP 401); no mirror is used to bypass the licence.
  - **IBM Granite 3.1 2B Instruct** (Apache-2.0, revision `bbc2aed5`) is chosen on access, licence, size and LoRA support only, before any evaluation.
- **Code:**
  - backward-compatible `--seed` / `--model` / `--eot` options for the trainers;
  - Granite options in the merge and serve scripts;
  - `pt_eval.py`: `--tokenizer`, the confirm split and de-duplicated model lists;
  - frozen first-cycle code remains at `9a9cb3d`.
- **Human labels:** none. The annotation packet is prepared (1,060 items, no labels); hard and gold-removed NO_CALL results stay provisional.

*Accepted.*

**D-079 · 2026-12-25 · Paper 1 replication outcome (window R1, freeze r1); window R2 cancelled by the research-priority update.**
- **Outcome on the fresh sealed confirm split** (1,388 primary items; Holm over Q1–Q5):

  | Test | Δ (pp) | 95% CI | Verdict |
  |---|---:|---|---|
  | Q1 SFT − base (3 seeds) | +7.08 | [+5.69, +8.57] | PASS |
  | Q2 GRPO − base | +4.23 | [+3.15, +5.36] | PASS |
  | Q3 SFT − GRPO | +2.86 | [+1.95, +3.79] | PASS |
  | Q4 compute-matched | +3.12 | [+2.16, +4.13] | PASS |
  | Q5 exposure-matched | +0.72 | [−0.29, +1.73] | inconclusive |
  | Q6 (SFT → GRPO) − SFT | −0.43 | 90% CI [−0.79, −0.14] | equivalent within ±1 pp |

  - **Seed variability:** SFT 97.3 ± 0.5, GRPO 94.4 ± 0.6.
  - **Consistency:** every seed's paired CI excludes 0 for Q1–Q3.
  - **Opened test replicates the first cycle:** SFT − base +9.25 pp; GRPO − base +6.05 pp.
  - **Serving regression:** agreement ≥ 99.5%.
- **Mechanism (PT-R6):**
  - GRPO from base saturates its own pool as well: informative groups fall from 39.5% to 7.6%;
  - prompts that are always wrong (5.7–7.1%) cannot be learned by this reward; SFT cuts them to 1.7%;
  - D2 restored signal without a test gain.
- **Position (arm D, now measured):** SFT → GRPO keeps SFT's robustness (gap −0.6 / −0.8 pp).
- **Compute:**
  - training 2.08 GPU-h;
  - shared-service downtime 11,058 s, about 23 minutes of it from a lost release signal (see `reports/PT_progress.md`);
  - restore verified twice.
- **Cancelled:** window R2 (Granite, GRPO beyond 300 steps, K-scaling) is **not launched**, per the research-priority update ("frontier model baseline first"). Granite, longer GRPO, more SFT / GRPO and Paper 2 are deferred until the user decides.
- **Recommendation:** CONDITIONAL GO for Paper 1, pending a second family, human labels and the frontier-model baseline.

*Accepted.*

**D-080 · 2026-12-25 · Baseline: frontier-model routing baseline (Kimi K3.1 on Bedrock); research decision.**
- **Priority update:** frontier-model baseline first. Window R2 is cancelled (D-079).
- **Repository:** `bedrock-runtime` is the canonical Bedrock repository (the only checkout; its origin already uses that name). The new module `benchmarks/tool_routing/` reuses `converse()` and imports the original Baseline prompt / scorer / frozen data.
- **Model:**
  - **Kimi K3.1** (`us.moonshotai.kimi-k3.1`), selected before any benchmark request;
  - Anthropic Claude Fable 5.2 / Opus 5.6 are listed but AccessDenied for this account;
  - temperature / topP are rejected by the model, so decoding is not deterministic.
- **Criteria:** pre-registered and committed before the run (`reports/BASELINE_research_decision.md` §1).
- **Run:** P1-B confirm, 5,600 / 5,600 successful; cost $25.10 at Kimi K3 standard prices (cap $60); 780 throttled attempts recovered.

  | Track | Accuracy |
  |---|---:|
  | Core | 93.8 [93.1, 94.5] |
  | Hard | 89.5 |
  | Unseen families | 89.7 |
  | Core NO_CALL | 85.2 |
  | K = 100 | 82.7 |

  | Paired vs Qwen2.5-7B | Δ (pp) | 95% CI |
  |---|---:|---|
  | Core | +10.4 | [+9.3, +11.5] |
  | NO_CALL | +0.4 | [−1.6, +2.4], n.s. |
  | K = 100 | +20.0 | — |

  - **Efficiency:** latency P50 / P95 620 / 3,077 ms (including retries); $4.48 per 1,000 decisions.
- **Outcome:** **C, significant problems remain** (NO_CALL < 90, K = 100 < 85); both efficiency limits are also exceeded.
  - **Qualification:** the NO_CALL part is partly inconclusive (unverified dataset labels; errors shared with the 7B).
- **Classification:** a descriptive comparison on an already-inspected split.
- **Decision recommended to the user:**
  - continue Paper 1 **reframed** as efficient specialised routing on the decisions that remain hard;
  - SFT first, GRPO not assumed;
  - a separately registered paired frontier evaluation on the Paper 1 split is required before any trained-vs-frontier claim;
  - human annotation of NO_CALL / hard items.
- **Not resumed:** no training without the user's decision.

*Accepted (pending the user's decision on continuation).*

**D-081 · 2026-12-25 · Paper 1 PT-F round: paired frontier comparison (blocked), scalability, automated failure analysis, accuracy–latency–cost. No training.**
- **Kimi K3.1 on the Paper 1 confirm split: NOT RUN.**
  - **Identity:** the default AWS identity is root (forbidden this round); the `research-user` IAM user lacks `bedrock:InvokeModel`; the admin role is not least-privilege.
  - **Budget:** no new budget was authorised.
  - **Ready:** the protocol (`PT_F1`), the R_name interface in bedrock-runtime (`4b36c4b`) and `config_paper1.yaml` (budget 0); dry-run estimate $6.13.
- **Hygiene:** bedrock-runtime `models.json` was sanitised (`ca963bf`). The historical exposure is documented in `SECURITY_NOTES.md`; history was not rewritten.
- **Window F1** (inference only): downtime 1,233 s; release signals succeeded first time (the driver now retries); restore verified twice; gpu-node-2 not contacted.
- **Scale benchmark (P1-B):**
  - no request-level overlap with Paper 1 training;
  - half the gold tools were trained.

  | Method | K = 5 | K = 100 |
  |---|---:|---:|
  | SFT (3 seeds) | 86.6 | 71.9 |
  | 7B | 85.3 | 68.0 |
  | Base | 76.7 | 50.7 |
  | Kimi (Tool-ID prompt, descriptive) | 89.3 | 82.7 |

  - **SFT − 7B, all K:** +3.0 [+0.6, +5.5].
  - **Position collapse at K = 100:** base +51 pp; SFT none.
- **Paper 1 confirm vs the 7B:** SFT +2.8 [+1.7, +3.9]; GRPO 0.0.
- **Perturbations:** under name masking SFT −0.9 pp vs base −15.5; under lexical-overlap removal SFT −5.0 vs 7B −9.9.
- **Labels:** 12 possibly ambiguous NO_CALL labels, provisional.
- **Efficiency:**
  - **Latency, SFT vs Kimi (same 200 items):** 118 vs 661 ms P50.
  - **Cost per 1,000 decisions:** $0.0066 (assumed $0.50 / GPU-h at 30% utilisation) vs $3.63–7.42 (estimated).
  - **Pareto set:** {Base, SFT}.
- **Recommendation:**
  - **CONDITIONAL GO** for the manuscript (efficient specialised routing; GRPO as a negative result).
  - **Blocking:** the paired Kimi run.
  - **Not started:** no training, Granite, annotation or Paper 2 without the user's decision.

*Accepted (pending review).*

**D-082 · 2026-12-25 · Paper 1: paired Kimi K3.1 comparison on the Paper 1 confirm split (PT-F1 executed).**
- **Authorisation:**
  - the user approved the $10 cap and applying the least-privilege policy `ToolRoutingKimiK31Invoke` (`bedrock:InvokeModel` on the Kimi K3.1 us inference profile and its foundation models only, profile-conditioned) to `research-user`;
  - applied once through `research-admin`; root keys were not used.
- **Run:**
  - 1,688 / 1,688 successful; 0 truncated; 0 invalid;
  - 202 throttled attempts recovered;
  - $5.31 (+ $0.05 dev smoke) estimated at Kimi K3 prices;
  - P50 586 ms.
- **Composition:** 1,688 = 1,388 primary + 300 hard (verified), reported separately.
- **Results** (identical prompt, candidates, parser):

  | Comparison | Primary 1,388 | NO_CALL track | Hard | All 1,688 |
  |---|---|---|---|---|
  | **SFT − Kimi** | **+0.2 [−0.7, +1.1]: non-inferior within 1 pp** | +3.3 [+1.3, +5.4] | **−13.9 [−18.6, −9.6]** | −2.3 [−3.5, −1.2] |
  | GRPO − Kimi | −2.7 [−3.8, −1.6] | — | — | — |
  | 7B − Kimi | −2.7 [−3.9, −1.4] | — | — | — |

- **Efficiency:** SFT about 5× faster (P50) and about 480× cheaper per decision ($0.0066 vs $3.14 per 1,000, stated assumptions).
- **Answer:** the specialised 1.5B SFT router **matches** Kimi K3.1 on standard routing at far lower latency and cost. It does **not** match it on hard semantic distractors or very large registries. GRPO adds no value.
- **Recommendation:** **GO** for Paper 1 manuscript preparation, with the stated limitations.
- **Not run:** the matched-interface Kimi scale benchmark (estimate $10.60; recommended cap $15).
- **Not started:** no training, Granite, annotation or Paper 2.

*Accepted (pending review).*

**D-083 · 2026-12-25 · Paper 1: matched-interface Kimi K3.1 scalability run (PT-F2 completed).**
- **Authorisation:** the user approved a $15 cap. Identity `research-user` (least-privilege). Protocol registered before the run (PT-F2), including an equivalence margin of ±2 pp on the pooled 90% clustered CI.
- **Runs:**

  | Run | Result | Cost |
  |---|---|---:|
  | Scale | 1,500 / 1,500 successful | $9.59 |
  | K = 20 position variants | 420 / 420 successful | $1.91 |
  | **Total** | | **$11.51** |

  The K = 100 position variants were not run: their cost would exceed the cap.
- **Results** (same 300 requests at K = 5–100, identical name prompts):

  | Router | K = 5 → K = 100 |
  |---|---|
  | Kimi | 89.7 → 82.3 |
  | SFT | 86.6 → 71.9 |
  | 7B | 85.3 → 68.0 |

  | SFT − Kimi | Δ (pp) | 95% CI |
  |---|---:|---|
  | K = 5 | −3.1 | [−6.3, +0.2] |
  | K = 100 | −10.4 | [−15.4, −5.7] |
  | Pooled | −6.6 | [−9.7, −3.6] |

  - **Equivalence:** not equivalent.
  - **Error profiles:** Kimi's wrong-tool rate is half of SFT's; SFT's NO_CALL accuracy is higher at every K.
  - **Position, Kimi K = 20:** +4.8 pp.
  - **Kimi cost:** $3.07 → $12.19 per 1,000 decisions from K = 5 to 100.
- **Consolidated conclusion:**
  - **Standard routing (~K = 10):** the specialised SFT router matches the frontier model at far lower latency and cost.
  - **Where the frontier model leads:** hard semantic distractors (−13.9 pp) and large registries (−10 pp at K = 100).
  - **GRPO:** adds no value.
- **Next:** manuscript preparation (`paper1-post-training/manuscript/paper1_draft.md`).

*Accepted (pending review).*

**D-084 · 2026-12-25 · Paper 1 methodological phase N1: literature, failure mechanisms, proposal (before any new training).**
- **Not yet ready for submission:** the methodological contribution is judged insufficient. The current manuscript and results are kept as a milestone (`paper1-post-training/manuscript/paper1_draft.md`, v0.1).
- **Literature (verified):** the proposed components already exist:
  - dynamic sampling (DAPO, Reinforce-Rej, online difficulty filtering, PODS);
  - rollout reallocation (Knapsack RL);
  - off-policy guidance (LUFFY);
  - curriculum (AdaRFT);
  - graded tool rewards (ToolRL);
  - functional hard negatives (tool-selection works).
  - **Consequence:** "Difficulty-Aware GRPO" is a provisional name for a combination evaluated in a new controlled setting. No component is claimed as new.
- **Mechanisms (existing data):**
  - SFT hard errors are semantic near-misses: the chosen tool is the most gold-similar distractor in 53–58% of cases, versus 11% by chance.
  - At K = 100 errors are diffuse, with a recency pull.
  - The GRPO pool contained no hard items and no K > 20, although SFT has 37% mixed groups on hard dev items.
- **Pre-registered gates:** `reports/PT_N1_method_proposal.md`.
  - **Design limits:** graded partial credit for "related" tools is not run (no verifiable tool semantics; it would reward near-misses).

*Accepted.*

**D-085 · 2026-12-25 · Paper 1 N2 data and the N3 / N4 pilot window plan.**
- **N2:**
  - **Families:** bge-m3 k-means (k = 40); 4 clusters (1,084 tools, name-level) held out of all N2 training.
  - **Training sets:** `train_hn` (4,000 requests; semantic / lexical / random distractors; K ∈ {5, 10, 20, 50, 100}), `train_ctrl` (the same requests / labels / K, random distractors), `train_hn_cur` (difficulty order), plus a 1,200-prompt GRPO pool.
  - **Eval splits:** dev (320 requests × K 5 / 20 / 100) and a **sealed** eval (600 requests × 5 K: seen, unseen tools, held-out families, NO_CALL).
  - **Audit:** passes (0 pid / text / skeleton / near-duplicate overlap; 0 unseen-tool or held-family leakage into N2 training).
  - **Ambiguity:** 11–16% of items flagged (distractor cos 0.80–0.88), not relabelled.
  - **Caveat:** held-family tools were in the ORIGINAL Paper 1 training, so that track is unseen only for N2-trained arms.
- **Trainer options** (defaults unchanged): SFT `--no-shuffle` (curriculum); GRPO `dyn_oversample` (dynamic sampling) and `anchor` (label anchoring of all-wrong groups).
- **Window plan** (`scripts/gpu/plans/pt_n4.plan`): three SFT arms (250 steps; batch 2 × 8; max length 3,072); three GRPO pilots from the dev-selected hard-negative SFT checkpoint, 30 min each.

*Accepted.*

**D-086 · 2026-12-25 · Paper 1 N3 / N4 pilot window: SFT arms complete; GRPO arms failed (OOM); decision.**
- **Window n4:**
  - **SFT arms:** S-HN, S-ctrl and S-HN-cur trained (1,087–1,428 s each; ≤ 23.5 GB; ≤ 73 °C).
  - **Selection and evaluation:** dev selection; final sealed N2-eval evaluation.
  - **GRPO failure:** the first GRPO job (uniform) hit **CUDA OOM** in rollout generation (64 × ~2.4k-token K = 100 prompts), so the plan aborted and **G-uni, G-dyn and G-anchor did not run.**
  - **Service:** restored and verified twice; downtime 5,729 s; gpu-node-2 not contacted.
  - **Not restarted:** the configuration was not changed and the jobs were not rerun (per instruction).
- **Freeze:** `results/PT_N_freeze.json` (21:06:19 UTC), written before any sealed output was read.
- **Results (sealed N2 eval):**

  | Arm | Joint [95% CI] |
  |---|---|
  | S-HN | 71.9 [70.2, 73.5] |
  | S-conv | 64.5 |
  | S-ctrl | 61.1 |
  | S-HN-cur | 57.3 |
  | Base | 50.8 |

  - **S-HN − S-ctrl:** +10.7 overall, but **tool items −3.7 [−6.0, −1.5]**: an abstention shift (NO_CALL 73.9 vs 19.7; missed calls +7.2; wrong tool −3.2).
  - **Earlier hard benchmark:** S-HN 49.0 vs S-conv 77.7 (Kimi 90.7).
  - **Curriculum:** harmful (label-order confound).
- **Decision:**
  - **CONDITIONAL GO** to complete the registered GRPO pilot with a memory fix (`gen_chunk` 16) and group-type logging;
  - **NO-GO for larger-scale experiments;**
  - no claims about GRPO.
- **Plan:** `reports/PT_N6_followup_plan.md`, awaiting approval.

*Accepted (pending review).*

**D-087 · 2026-12-25 · Paper 1 N4-G: complete the registered GRPO pilot (approved window, ~2 h).**
- **Scope:** the three registered arms of D-085 (G-HN-uni, G-HN-dyn, G-HN-anchor) from the frozen start checkpoint `ckpt/pt/n3/hn_merged` (= dev-selected `hn248`, D-086 freeze). Same pool, configs, G = 8, 8 trained groups per step, 75 steps, save every 25, 30-min time limit per arm, same reward and objective.
- **Memory-only deviations (registered before training):**
  - generation chunk 64 → **16** (`gen_chunk` in the three configs); the window preflight (`scripts/gpu/pt_n4g_preflight.sh`, one full step on the 16 longest K = 100 prompts with the dyn config) may lower it to 8 or 4 (first chunk with peak reserved ≤ 21 GiB);
  - `PYTORCH_ALLOC_CONF=expandable_segments:True`;
  - side effect: the sampled rollouts differ from what a 64-chunk run would have drawn (different RNG consumption); the step-1 log of the failed run is not reused.
- **Logging added (no effect on training):** per step, group types (all-correct / all-wrong / mixed) for drawn, pre-anchor and trained groups, by prompt label; non-zero advantages; within-group reward variance; mixed groups and non-zero advantages per GPU-minute; NO_CALL rate on tool prompts (missed-call tendency).
- **Checkpoints served:** step025, step050 and the last saved step (`last`; step075 unless the time limit stops a run earlier; missing step dirs link to `last`).
- **Selection:** dev only, the unchanged `pt_r_select.py` rule.
- **Evaluation status:** the N2 eval split was inspected in D-086, so it is **no longer a sealed confirmatory set**. It is used for the registered pilot comparison only; any confirmatory claim needs a fresh confirmation set.
- **Gates:** G1–G5 of `reports/PT_N1_method_proposal.md`, unchanged; the primary comparison is the best GRPO arm vs S-HN (its start). Tool-item accuracy and NO_CALL accuracy are reported separately as secondary analyses (the D-086 abstention-shift mechanism).
- **Not in scope:** no new methods, reward changes, SFT runs, annotation, Bedrock calls or Paper 2.

*Accepted (user approval of the window).*

**D-088 · 2026-12-26 · Paper 1 N4-G results: registered GRPO pilot complete; NO-GO for the difficulty-aware GRPO line.**
- **Window n4g (gpu-node-1 only):**
  - **Memory:** preflight on 16 K = 100 prompts at generation chunk 16 peaked at 9.08 GiB.
  - **Training:** uni 74 steps, dyn 59 steps, anchor 74 steps (30-min limit each; ≤ 9.13 GB; ≤ 74 °C; about 97% utilisation).
  - **Service:** downtime 6,829 s; the 7B service was restored and verified independently.
  - **Dev selections:** uni025, dyn050, anc025, frozen in `results/PT_N4G_freeze.json` (01:36:44Z) before eval outputs were read.
- **N2 eval** (inspected in D-086; pilot comparison only): GRPO − S-HN start:
  - **Overall:** +0.8 to +1.0.
  - **Correct-tool:** **+2.7 to +4.0** (CI > 0).
  - **NO_CALL:** **−4.7 to −8.1** (CI < 0).
  - **K = 50 + 100:** +0.0 to +0.8 (CIs include 0).
- **Difficulty-aware variants vs uniform GRPO:**
  - **dyn − uni:** −0.1 [−0.8, +0.6].
  - **anchor − uni:** +0.0 [−0.3, +0.4].
- **Mechanism (post-hoc):** selection accuracy when both models call is unchanged (+0.1 to +0.3, CIs include 0). GRPO converts missed calls to calls (about 2 : 1 correct : wrong) and raises unnecessary calls.
- **Signal:**
  - **Drawn groups:** 53% mixed (vs about 11% on the old pool).
  - **Dynamic sampling:** 91% of trained groups mixed and +37% non-zero advantages per GPU-minute, with no accuracy benefit.
  - **Anchoring:** 56 groups anchored (9.5%).
- **Gates** (best by dev = G-anchor vs start):
  - **G1:** pass (+4.0 [+3.1, +4.9]; a threshold effect).
  - **G2:** fail.
  - **G3:** fail (NO_CALL −8.1 [−10.5, −6.0]).
  - **G4:** pass (by construction).
  - **G5:** pass.
- **Decision:**
  - **NO-GO** for further difficulty-aware GRPO experiments and for scale-up; no replication (registration rule).
  - Do not claim the method is novel.
- **Follow-up:** `reports/PT_N6_followup_plan.md`, Option A (a diagnostic study of the call-threshold trade-off: dev operating-point analysis, call scores, a fresh confirmation set) or Option B (stop), awaiting approval.

*Accepted (pending review).*

**D-089 · 2026-12-26 · Paper 1 N7: decision-decoupling diagnostic study (CPU only); difficulty-aware GRPO closed as NO-GO.**
- **Closure:** the D-088 NO-GO stands; all results, gates, checkpoints and artifacts are preserved.
- **N7-A (existing predictions only, no node contact):**
  - **Metrics:** per-model call metrics with explicit denominators.
  - **Call AUROC:** from the stored first-token p_call / p_nc.
  - **Decomposition:** exact split of tool-item changes into call behaviour vs discrimination; paired transitions.
  - **Matching:** downward call-rate matching with dev-fitted τ (exact).
  - **Subsets:** K, semantic / lexical hardness, unseen tools / families, flags.
  - **Historical benchmarks:** kept separate (Kimi only there).
- **Findings:**
  - **GRPO from S-HN is entirely a call-threshold effect:** 98% call part; AUROC −0.003; calibrated to the start's call rate: +0.1 [−0.5, +0.7].
  - **Hard-negative SFT improves call ranking:** AUROC 0.870 vs 0.612 control. Calibrated down, the control and original SFT are 12.4 / 9.7 pp worse.
  - **No method improves discrimination over original SFT.** Original SFT over base: +12.4.
  - **K degrades both decisions.**
  - **The Kimi gap is mostly discrimination** (+13.1 at K 50 / 100).
  - **Two-stage composite** of existing predictions: +1.6 [+0.0, +3.2] over S-HN (exploratory, post-hoc).
- **N7-B: prepared, not launched.**
  - **Plan:** `pt_n7b.plan` / jobs.
  - **Mode:** `pt_eval.py --forced-only / --only-label / --nocall-seq` (stub-server test).
  - **Size:** about 39k requests, about 38–46 min of shared-7B downtime.
  - **Criteria:** R1–R4, pre-registered.
- **N7-C: verified literature.**
  - **Already established:** the decomposition (MetaTool, When2Call); the abstention trade-off (When2Call; concurrent Tools Inside-Out, arXiv:2612.35696).
  - **Not novel:** the decomposition, calibration, and their combination.
- **N7-D:** Methods A–C and the mandatory Method D baseline, plus the N2-confirm2 design; proposals only.
- **Decision: CONDITIONAL GO.** Matched-call-rate inference (N7-B) is needed to resolve whether S-HN's advantage survives upward and whether any arm differs in forced-choice discrimination. No GPU execution without approval.

*Accepted (pending review).*

**D-090 · 2026-12-26 · Paper 1 N7 / N8: approved N7-B inference window. Execution plan recorded before running.**
- **Approval:** the user approved the prepared N7-B window (inference only; about 38–46 min of shared-7B downtime; gpu-node-1 only). The difficulty-aware GRPO line stays closed (D-088).
- **Integrity (verified before execution):**
  - commits 12c8b10 and 83e886f on main;
  - N2 dev / eval sha256 match `data/manifests/derived/pt_n2.json` (candidate order is part of the hashed files);
  - all 30 stored prediction files match their freeze records;
  - checkpoint sha256 values are compared on the node with the serve-time records (`results/pt_runs/n4*/serve_*.adapters_sha256`, `pt_n4g.json`).
- **Models:**
  - the approved eight: Base, S-conv, S-ctrl, S-HN (hn248), S-HN-cur (cur186), G-uni (uni025), G-dyn (dyn050), G-anchor (anc025);
  - plus the merged S-HN start for Tier 1 only, because it is the registered GRPO reference (PT_N7B §2). Adding S-HN-cur follows the approval; it was optional in the prepared plan.
- **Requests:**
  - **M0:** 60-item greedy reproducibility per model plus the registered log-prob semantics check (5 items, 2 models);
  - **Tier 1:** forced-choice tool on all tool items, dev 720 + eval 2,250, 9 models;
  - **Tier 2:** forced tool + NO_CALL sequence log-prob on dev 960, 8 models;
  - **Total:** about 43k requests.
- **Forced choice:** constrained to the candidate names only (vLLM `structured_outputs.choice`), so NO_CALL and invalid names are impossible; checked in the analysis (INVALID count must be 0).
- **Safety:** watchdog 58 min; the EXIT trap restores the 7B service. Tier 2 on eval is not run (it needs separate approval).
- **Criteria:** R1–R4 of PT_N7B §6, unchanged. Thresholds come from dev only. The N2 eval is diagnostic.

*Accepted (user approval).*

**D-091 · 2026-12-26 · Paper 1 N7 / N8 results: NO-GO for decision decoupling (registered Outcome 1); confirmation set built; manuscript evidence consolidated.**
- **N7-B window (D-090):**
  - **Downtime:** 1,692 s.
  - **GPU:** ≤ 21.9 GB, ≤ 77 °C.
  - **Requests:** about 42.6k, no failures.
  - **Service:** restored and verified independently.
  - **Reproducibility:** 538 / 540 greedy items reproduced.
  - **Forced choice:** NO_CALL impossible; 1–2 invalid items, counted wrong.
  - **Scores:** the log-prob check showed post-constraint log-probs, so the sequence scores S2 / S3 are invalid (pre-registered handling: S1 only).
- **Registered criteria (unchanged; dev-only selections frozen in `results/PT_N7B_freeze.json` before the eval analysis):**
  - **R1 holds:** S-HN at S-conv's call rate: correct-tool −0.1 [−1.5, +1.5].
  - **R2 no difference:** forced choice S-HN − S-conv −0.7 [−2.1, +0.9]; G-uni − start +0.3 [−0.1, +0.7].
  - **R3 fails:** best detector + best chooser vs best calibrated single +0.4 [−0.1, +1.0]; user pair S-HN + S-conv +0.4 [−0.8, +1.5]; about 2× inference.
- **Other findings:**
  - **Call AUROC:** S-HN 0.870 vs S-conv 0.659.
  - **Forced choice:** S-conv 82.4, S-HN 81.7, GRPO 82.0–82.3, base 66.1; K = 5 → 100: 90 → 73–76.
  - **Large K:** within-K, distractor density is the main association (S-conv K = 100: 86 → 65%). Training coverage is not supported as a cause; ordering is not supported for trained models. The Kimi gap is mainly discrimination.
- **N8-A:**
  - **Set:** N2-confirm2 = 610 independent requests (305 tool / 305 NO_CALL) × 5 K. The audit passes.
  - **Shortfall:** below the 1,000–1,500 target. The binding constraint is genuine NO_CALL availability; the Paper 2 reserved region is not used.
  - **Status:** unevaluated; `pt_eval.py` refuses it without `PT_N8_CONFIRM_APPROVED=1`.
- **N8-B:** literature verified (flagged citations resolved). The open gap is narrow: small generative selectors trained for discrimination at controlled K with calibration-controlled evaluation.
- **Decision:**
  - **Outcome 1, NO-GO:** the decision-decoupling method line is closed; negative findings preserved; superseded proposals bannered (paths unchanged).
  - **Recommendation:** manuscript consolidation (v0.2 research update + claim-to-evidence table).
  - **Optional separately justified direction:** Hypothesis B / D discrimination pilot, about 1.2 GPU-h pilot plus two inference windows, **awaiting approval**.
- **Not started:** no training, further GPU windows, Bedrock calls, annotation, confirm2 evaluation or Paper 2.

*Accepted (pending review).*

**D-092 · 2026-12-26 · Paper 1 N9: semantic tool discrimination, preparation phase (CPU only) → CONDITIONAL GO; pilot prepared, not launched.**
- **Scope:** the GRPO and decision-decoupling lines stay closed (D-088, D-091); their results, criteria and artifacts are unchanged. CPU only; no node contact, Bedrock, annotation, confirm2 evaluation or Paper 2.
- **N9-A literature** ([PT_N9A](reports/PT_N9A_literature_novelty_review.md)):
  - **No methodological gap.** E2 = Click / CPO on in-context tool names (FIRST is the closest setting); E3 = PRO's first factor / ListNet top-1 + SFT (LLM-as-Jev is the closest application).
  - **Dataset:** a refinement of ToolMATH.
  - **Framing:** empirical contribution. The priors are pessimistic (2610.35981, 2510.14824).
- **E2 vs E3, verified:**
  - At τ = 1 the listwise term is exactly name-weighted SFT in the saturated regime (unit test), so it is consolidated into the **E1w** control (tool-item weight 1 + λ).
  - E2 (InfoNCE over ≤ 8 mined functional near-duplicates, τ 1) is primary.
  - E3 (all K, τ 0.5) is exploratory, under Plan B.
  - λ = 1 for all; values fixed before training.
- **N9-B data** (`data/manifests/derived/pt_n9.json`; audit `results/PT_N9_audit.json` ok):
  - **train:** 4,000 rows. The 1,713 NO_CALL rows are N2 `train_hn` verbatim (token-identical to S-HN). The 2,287 tool rows are training-region requests in capacity-aware (K, density) cells with exact near-duplicate counts.
  - **First design replaced before any freeze:** reusing N2 tool requests forced 532 / 912 high-density downgrades.
  - **dev / diag:** dev 100 and diag 396 fresh independent requests in matched low / mid / high triples, length-matched to a 0.38% median.
  - **Diag shortfall (documented):** diag is below the planned 450, because only 496 independent requests qualify (gold cap raised 2 → 4).
  - **Relations:** rule-based, not validated.
  - **Ambiguity flags:** up to 70% of high-density diag items, confounded with density; registered sensitivities.
  - **Pre-existing overlap:** an N2 `train_hn` request (TF-IDF 0.842) near-duplicates confirm2 p034485. It is not in N9 train; the pid is registered for exclusion (`results/PT_N9_confirm2_exclusions.json`).
- **N9-C / E:**
  - **Scoring:** packed teacher-forced candidate scoring (one forward instead of K; unconstrained; never vLLM post-constraint log-probs).
  - **Logits:** computed only at scored positions.
  - **Trainer:** `pt_n9_train.py`.
  - **Tests:** 13 tests (packed = naive under transformers 4.57.6; the real trainer runs every arm on CPU, reproducibly).
- **N9-F / G** ([PT_N9G](reports/PT_N9G_preregistered_pilot_plan.md)), frozen before training:
  - **Primary H1:** E2 − E1 forced choice on diag K 50 / 100 high density, ≥ +3 pp with CI > 0.
  - **Fixed-sequence H2:** E2 − E1w, CI > 0.
  - **Gates:** C3 scale, C4 call-neutral discrimination, C5 non-degradation, C6 compute ≤ 1.25×.
  - **Power:** MDE ≈ 3.9–5.1 pp, i.e. a screening pilot.
- **GPU proposal (not approved):**
  - **W1 training:** Plan A E1 / E1w / E2 ≈ 1.2 GPU-h, ≈ 80 min downtime. Plan B + E3 ≈ 1.6 GPU-h, ≈ 107 min.
  - **W2 / W3 inference:** ≈ 30–43 min each.
  - **Safeguards:** in-window pack check, memory preflight and time gates; gpu-node-1 only.
- **Decision:** **CONDITIONAL GO.** Open conditions: novelty (empirical framing), power, label quality, Plan A / B, and W1 downtime. **Waiting for explicit approval.**

*Accepted (pending review).*

**D-093 · 2026-12-26 · Paper 1: Unified Tool Routing Benchmark and evaluation standardization (CPU only); N9 paused.**
- **N9 paused:** the user paused N9 before any window; Plan A and Plan B are not approved. No node was contacted and nothing was trained.
- **Permanent policy** ([benchmark README](paper1-post-training/benchmark/README.md)):
  - one fixed primary benchmark, **UTRB-v1**, for every current and future method;
  - one sealed final confirmation benchmark, **confirm2**;
  - diagnostic sets that supplement but never replace it;
  - separate training / dev data;
  - joint, forced, calibrated and native protocols kept separate;
  - thresholds fitted on dev only;
  - a missing cell is never filled.
- **Inventory** ([PT_unified_dataset_inventory](reports/PT_unified_dataset_inventory.md)):
  - every reported count verified;
  - the candidate-scale set is byte-identical to the Baseline confirm scale track (300 requests);
  - 10,094 independent requests across the 7 evaluation sets.
- **UTRB-v1:** the N2 eval items unchanged, minus 32 requests overlapping the union of all training sets (including the prepared N9 train; trigram ≥ 0.5 / TF-IDF ≥ 0.80 in both directions). 568 requests × K = 5–100 = 2,840 items; development-era (inspected); `manifests/utrb_v1.json`.
- **Contamination:**
  - the legacy PT test / PT-R1 have 42–51 near-duplicates vs PT SFT data under the stricter rules;
  - PT-R1 shares 194 requests with Baseline train (CPU supervised baseline only);
  - the held-out-family column is contaminated for PT-era models;
  - confirm2: 609 eligible requests (p034485 excluded).
- **Registry:** 31 methods with checkpoint hashes (recorded, not re-verified); N9 = NOT TRAINED. The prediction registry has 389 entries.
- **Coverage on UTRB-v1:**
  - COMPLETE (joint + forced) for base, original SFT, control / hard-negative / curriculum SFT, S-HN merged and the three N4 GRPO arms; original GRPO joint only.
  - Calibrated / combined routers derived; BM25 / keyword run on CPU.
  - MISSING: 7B, seeds 43 / 44, SFT → GRPO, filtered / extended GRPO, Kimi.
  - The Kimi PT-R1 and scale runs are reusable on their own items.
- **Results (single seed):**
  - **Forced choice is flat:** original SFT 82.4, hard-negative SFT 81.7, GRPO 82.0–82.3 (all within ±0.7 pp of original SFT, CIs span 0).
  - **Joint gains are call-decision gains:** hard-negative SFT / GRPO / calibrated S-HN / combined routers reach +7.3 to +8.3 pp overall vs original SFT, through NO_CALL.
  - **Quality:** the within-K density association falls from −18.1 pp (all items) to −4.7 pp on unflagged, non-lexically-ambiguous items. On clean high-density items trained models reach 86–90% forced.
- **N9 reassessment:** **not justified at this stage** ([PT_N9_reassessment](reports/PT_N9_reassessment.md)); criteria preserved.
- **Prepared, not run:**
  - one local window (≈ 39k requests, ≈ 31–37 min downtime, ≈ 0.6 GPU-h);
  - the 7B on the shared service (≈ 5–6 min, no downtime);
  - Kimi ≈ 3,000 requests ≈ $19 (estimated, not billing);
  - bge-m3 / supervised LR / hybrid on CPU after a weights download.
- **Not done:** no inference, training, Bedrock, annotation, confirm2 evaluation or Paper 2.

*Accepted (pending review).*

**D-094 · 2026-12-26 · Paper 1: UTRB-v1 completed: every available method on identical items (approved inference; Bedrock cap $25).**
- **UTRB-v1 unchanged:** 568 requests, 2,840 items (2,105 tool / 735 NO_CALL), source sha256 fcd48820…. Ambiguity results are supplementary (`manifests/utrb_v1_supplementary.json`).
- **Local window `utrb_w1`** (gpu-node-1 only):
  - **Pre-stop checks:** all 8 checkpoint sha256 values matched the registry, the restore preflight passed, and 338 GB disk was free.
  - **Workload:** 39,000 requests (SFT s43 / s44, GRPO s43 / s44, extended GRPO, SFT → GRPO, filtered GRPO joint + forced; original GRPO forced).
  - **Downtime: 1,177 s (19.6 min).** About 0.32 GPU-h; peak 21,955 MiB; ≤ 77 °C.
  - **Restoration:** the 7B was restored and verified by the close script and independently (health 200, model listed, test reply, 20.2 GB).
- **Qwen 7B on the shared service:** 3,000 items joint + forced at 8 workers, 616 s; no failures.
- **Kimi K3.1** (bedrock-runtime 428b1bc; `utrb_v1` split = the 2,840 manifest ids):
  - 2,840 / 2,840 successful; 0 failures, truncations or invalid outputs; 433 throttled retries.
  - **Estimated $21.31 + $0.03 smoke = $21.34 ≤ $25** (Kimi K3 proxy prices; not billing).
  - Temperature and top-p are unsupported (not sent); no forced choice.
- **CPU baselines:**
  - random ×2, keyword, BM25, bge-m3 (public revision 5617a9f6, downloaded anonymously; CPU embeddings agree with the GPU ones at cosine ≥ 0.99999);
  - supervised LR ×2 (refit reproduces P1-C 5,600 / 5,600);
  - thresholds fitted on N2 dev;
  - the P1-E4 hybrid is MISSING (components not available).
- **Validation:** 36 prediction files pass `utrb_validate.py`.
- **Results** ([PT_unified_comparison](reports/PT_unified_comparison.md)):
  - **SFT vs base:** SFT +13.5 pp overall / +16.5 forced over base (3 seeds: forced 82.5 ± 0.3).
  - **GRPO from base** is worse (forced 70.8 ± 0.6).
  - **Later recipes:** SFT → GRPO / filtered GRPO equal SFT. No recipe moves forced choice beyond ±0.7 pp of SFT.
  - **N-phase joint gains** (+7.3 to +8.3) are call-decision gains; calibrated hard-negative SFT gives 71.9 vs 72.2 for the best GRPO.
  - **7B ≤ post-trained 1.5B** (forced −2.6 [−5.0, −0.2]).
  - **Kimi:** best tool selection (90.9 correct tool; 97.5 on unambiguous high density; +7.0 [+2.5, +12.4] vs the small model's forced choice; only −5.5 pp from K = 5 to 100) but 7.8% NO_CALL. Overall 69.4 vs 72.2 for the best small model (−2.8 [−6.4, +1.1]).
  - **Density:** the association falls to −2.6 to −6 pp on unambiguous items.
- **Benchmark caveats (documented):**
  - UTRB NO_CALL items offer request-matched tools; NO_CALL accuracy measures the N2 abstention convention.
  - The retrieval routers face BM25 / embedding-mined distractors.
- **N9:** still PAUSED. Kimi's gap on clean hard items satisfies condition 1; label validation and power remain unmet ([PT_N9_reassessment](reports/PT_N9_reassessment.md)).
- **Confirm2:** sealed; [final confirmation plan](reports/PT_final_confirmation_plan.md) prepared (609 eligible requests), **awaiting approval**.
- **Not done:** no training, annotation, confirm2 evaluation or Paper 2.

*Accepted (pending review).*

**D-095 · 2026-12-26 · Paper 1 final confirmation: frozen methods evaluated once on confirm2.**
- **Freeze:** `results/PT_confirm2_freeze.json` (b11bfd2), written and pushed before any confirm2 output.
  - 30 methods with checkpoint sha256 values;
  - thresholds copied from D-094 (fitted on N2 dev);
  - CPU thresholds frozen;
  - five primary contrasts with Holm;
  - exclusion p034485, giving 609 eligible requests;
  - analysis / evaluator / plan sha256 values.
- **Kimi budget:** the plan's estimate ($13–15) was wrong; the dry run gave $25.73. The user approved a $30 cap (addendum `results/PT_confirm2_freeze_addendum.json`; no change to methods or contrasts).
- **Execution:**
  - **Local window:** all 17 checkpoints re-verified; 103,700 requests; **downtime 2,583 s (43.1 min)**; ≤ 78 °C. The 7B was restored and verified (close script and independently).
  - **7B (shared service):** 639 s.
  - **Kimi:** 3,050 / 3,050, **est. $21.01** (proxy pricing; ≤ $30).
  - **CPU routers:** frozen thresholds.
  - **Validation:** 26 output files validated; sealed hashes and the analysis-code hash verified.
- **Primary results** (3,045 items, Holm):
  - **C1** SFT − base: **+16.4 [+14.4, +18.4], rejected**.
  - **C2** calibrated hard-negative − calibrated original SFT: **−5.0 [−7.0, −3.0], rejected (reversed from UTRB-v1)**.
  - **C3** anchoring GRPO − start: **+1.7 [+0.8, +2.6], rejected** (forced choice unchanged).
  - **C4** SFT − 7B: +0.2 [−1.7, +2.1], not rejected.
  - **C5** SFT − Kimi: −1.1 [−3.1, +0.8], not rejected.
  - **Sensitivity:** all 610 requests give the same conclusions.
- **Secondary:**
  - **Forced choice:** SFT-derived recipes are within ±0.5 pp of SFT (89.1). GRPO from base −6.8; base −9.6.
  - **NO_CALL:** on confirm2's genuine NO_CALL items, original SFT abstains 75.9% (13% on UTRB-v1). The hard-negative arms over-abstain.
  - **Kimi:** correct tool 95.6, NO_CALL 70.5.
  - **Seeds:** SFT forced 89.2 ± 0.1 over 3 seeds.
- **Disclosure:** the Kimi runner printed one aggregate count before the frozen analysis ran; no analysis decision depended on it.
- **Reports:** [PT_final_confirmation_results](reports/PT_final_confirmation_results.md); evidence update v0.4.
- **Not done:** no training, annotation, N9 or Paper 2.

*Accepted (pending review).*


**D-096 · 2026-12-26 · Roadmap revision: skill-first tool routing (S0, research preparation only).**
- **Direction:** skill optimization is studied before further model post-training.
  - **Paper 1 (working):** skill optimization vs model post-training for tool routing.
  - **Paper 2 (working):** continual skill learning in non-stationary agent environments, with a frozen model.
  - These are working directions, not titles or novelty claims.
- **Preserved, not reopened:**
  - the completed post-training study (D-073 to D-095);
  - the Baseline;
  - UTRB-v1;
  - confirm2 (frozen historical confirmation; not used for skill optimization and not called independent for skill methods);
  - N9 (paused).
- **S0 work:**
  - verified literature review (about 120 works over 15 topics, five agents plus an independent 10-item spot-check) with a comparison matrix;
  - skill levels S0–S3 (Paper 1 = S1 / S2);
  - gap analysis;
  - controlled factorial design (E0–E7) with length / rewrite / shuffle / single-rewrite controls and multi-axis budgets;
  - cross-model transfer and model-change design;
  - interference plan;
  - production architectures A / B / C (a separate axis);
  - Paper 2 foundations;
  - CPU pool audit (`paper1-post-training/skills/s0_pool_audit.py` → `results/S0_pool_audit.json`).
- **Findings:**
  - **Literature:** every proposed mechanism already exists. Closest: Prompt Optimization for Decision Models (2612.23206), A Single Rewrite Suffices (2606.30775; pair editing < 0.5%), JTPRO, VGCO, Skill++, Trace-Free+. Small-model evidence favours fine-tuning (2612.05231).
  - **Remaining gaps are empirical** (G1–G6): a controlled skill-vs-SFT/GRPO comparison at 1.5B, base → SFT transfer, per-edit interference, error attribution.
  - **Data:** 704 independent eval-region tool requests remain, but only 55 genuine NO_CALL. A balanced confirm3 of about 640 requests requires reserving all 320 independent genuine NO_CALL requests.
- **Recommendation:**
  - **CONDITIONAL GO** for a minimum skill pilot: 3 windows of ≤ 60 min (about 1.5 h downtime), 0 training, Bedrock cap $175 (proxy), confirm3 sealed first. **Awaiting approval.**
  - **NO-GO** for Paper 2 experiments now.
  - [S0_research_decision.md](reports/S0_research_decision.md).
- **Not done:** no GPU use or node contact; no Bedrock calls; no skill optimization; no training; no annotation; no confirm2 reuse.

*Accepted (pending review).*
