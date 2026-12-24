# P4-F — Corrective SFT dataset and evaluation suites (P4F-B, P4F-D)

- **Builders:** `scripts/p4f_build_data.py` (seed 8101) and `scripts/p4f_build_eval.py` (seeds 7101, 7201).
- **Manifests:** `data/manifests/derived/p4f_data.json` and `p4f_eval.json`.
- Both were built and frozen before any P4-F training (D-058).

## Design principles (from `reports/P4F_root_cause_analysis.md`)

1. **Post-response decisions in both prompt conditions.**
   - `env`: the Phase 3 system prompt and the 15 environment tools.
   - `plain`: no project system prompt, so the Qwen2.5 default applies as in BFCL. The date and user context move into the user message, and the 15 tools are listed with 0–6 irrelevant xLAM-*train* tool definitions, in shuffled order.
   - Each demonstration is assigned a format at random: 388 `env`, 398 `plain`.
2. **Retryable and permanent errors are separated.** Transient errors (G1/G6) are retried; permanent failures (G5) and missing records (G3) end with a report to the user; invalid arguments (G2) are fixed rather than repeated.
3. **Long, entity-rich questions are answered directly with tools available.** These are GSM8K *train* worked solutions; the `<<…>>` calculator annotations are stripped and each solution ends with `#### N`.
4. **Every tool demonstration is executed and validated.** Each runs in a fresh `ToolEnv` and is kept only if the environment's validators pass (14 of 800 failed and were dropped). Answers are rewritten into natural sentences where the oracle answer was a stub, then re-validated.

## Categories (786 validated demonstrations)

| category | families / sources | demos | share (examples) | share (supervised tokens, T2) |
|---|---|---|---|---|
| A direct answer, tools available | GSM8K train (110, 3 instruction paraphrases, never the evaluation's exact wording); 50 facts; 20 arithmetic; 20 note summaries + 10 list-formatting items (written for P4-F); 30 "no suitable tool" (E2 family) | 226 | 28.8% | 20.4% |
| C successful termination | A1, A2, B1, B2, B4, D1, D2, H1, H2 (single sufficient call, then answer; H2 = no repeat call) | 200 | 25.4% | 18.4% |
| B/D required invocation + continuation | C1 search→get (70), C2 retrieve→calculate (70), C3 (30), B3 relative dates (30) | 200 | 25.4% | 42.5% |
| E failure recovery | G1 14, G6 14 (retry); G5 18 (stop); G3 18 (report missing); G2 16 (fix argument) | 80 | 10.2% | 11.2% |
| F/G clarification + semantics | F1 defaults 15, F2 ask 25, F3 omit optional 20, B5 filters 20 | 80 | 10.2% | 7.5% |

Post-response actions in T2: after a successful result, 499 answers and 340 calls (necessary continuations); after an error, 36 answers and 44 calls.

The token shares differ from the example shares, as the brief anticipated: multi-step demonstrations carry 42.5% of the supervised tokens but only 25.4% of the examples. Supervised tokens split into 30,031 for calls and 17,849 for final answers.

## Mixtures (trained from s20w, 60 steps = 960 samples each)

| mixture | content | rows (train / val) | what is supervised |
|---|---|---|---|
| **T1** invocation only | the 786 demonstrations; tool demos truncated after their first assistant action | 747 / 39 | first action only: call or direct answer (28,490 supervised tokens) |
| **T2** invocation + termination | the 786 full trajectories | 747 / 39 | every assistant turn |
| **T3** T2 + replay | T2 + 300 rows sampled from s20w's own mixture (mix20w) | 1,032 / 54 | every assistant turn; the replay is 27.6% of rows and 23.5% of supervised tokens |

- T3 example shares, including replay: A 20.8%, C 18.4%, D 18.4%, E 7.4%, F/G 7.4%, replay 27.6%.
- The replay rows add further no-tool (When2Call) and execution examples, so T3's overall no-tool share is about 27%. That is near the brief's provisional 30%.
- Mean sequence length is 3.4–3.8k tokens, maximum 5,486. The 15 tool schemas alone take about 3k tokens.

## Audits

| audit | result |
|---|---|
| templates | P3 *train* templates t0/t1 only (assert), fresh generation seed |
| evaluation prompts | 0 training prompts match a P3 dev/holdout, P4-E confirm, P4-F confirm or P4-F GSM evaluation prompt (normalised text) |
| GSM8K | the 100 P4-F dev items are excluded; no GSM8K test question is used (normalised-text check: 0 train questions identical to a test question) |
| BFCL | no BFCL data of any kind (the xLAM distractor tools come from the Phase 2 xLAM *train* pool) |
| duplicates | 35 exact duplicates (same prompt and trajectory) dropped |
| conflicting labels | 0 prompts with different first actions across demonstrations |
| masking | 4,472 supervised spans across T1–T3: none contains a tool response, user or system text; every span ends with `<|im_end|>` |
| template consistency | 180 assistant turns: training prefix = inference prompt (both formats) |
| loader | node CPU dry run (2 steps from s20w): adapter reload diff 0, logits identical |

## Evaluation suites (frozen before training)

| suite | dev (selection) | confirm (final window, once) |
|---|---|---|
| environment tasks | P3 dev (192) in `env` and `plain` format | new-seed set (7101, 402 tasks, 0 shared worlds) in both formats |
| GSM8K with tools, **executed** | 100 GSM8K train items | 250 GSM8K test items (the general suite's gsm8k 200 + tools_gsm 50 indices) |
| BFCL multi-turn | even scenarios (400 runs) | odd scenarios (400 runs) |
| BFCL single-turn | dev (300) | frozen holdout (3,175) |
| general suite | GSM8K (no tools), IFEval, NQ-Open, single-turn tools_gsm / tools_nq | same, re-run in the final window |

- In the executed GSM8K suite a `calculate` call is legitimate. The suite separates direct answers, calculator use, irrelevant tools and missing answers, and splits failures into inappropriate invocation and reasoning errors.
- **Independence:** the environment confirmatory set reuses the Phase 3 holdout templates (188 prompts identical to earlier holdout prompts, with new worlds), so environment confirmatory results are exploratory. BFCL, GSM8K, IFEval and NQ were authored independently of this project.
- **Selection** uses dev only. BFCL multi-turn is split by scenario so that model selection never sees the confirmatory half.
