# P4E-A — Why the original Execution SFT over-called, and the balanced demonstration set

**Inputs.**
- The original Phase 4 demonstrations: `data/processed/p4/execsft_*`, 218 rows (manifest `data/manifests/derived/p4_execsft.json`).
- Arm E's Phase 4 dev, holdout and BFCL traces.
- The new builder [`scripts/p4e_build_demos.py`](../scripts/p4e_build_demos.py), manifest `data/manifests/derived/p4e_demos.json`.

All demonstrations come from **training templates only** (t0/t1 of the 24 core families). No dev, holdout or confirmatory task, validator or oracle was used.

## 1. Diagnosis of the original Execution SFT (arm E)

| aspect inspected | original demonstrations | consequence observed in arm E |
|---|---|---|
| tool-required vs no-tool distribution | **91.7%** of rows open with a tool call. Only 12 of 218 (5.5%) are no-tool answers (E1 direct 6, E2 unsupported 6), plus 5 clarifications. | Unnecessary calls on no-tool tasks: 83% (dev) and 96% (holdouts). 100% tool calls on GSM8K-with-tools. BFCL irrelevance errors 23 → 78. |
| sample composition | 36% from the four hardest families (C1/C2/G1/G6: 19 + 19 + 18 + 18). 97 of 218 rows are multi-turn with 2–5 calls. | Strong prior towards long call chains: 39/192 dev episodes hit the 8-turn limit (looping `search_email` / `get_email`). |
| supervised-token mix (assistant-only masking, `supervise="all"`) | **81.5%** of supervised tokens are tool-call JSON. Final answers average 12 tokens. | The loss is dominated by "emit a call". The decision *not* to call is a small fraction of the gradient. |
| assistant loss masking | **Correct**: every supervised span is an assistant turn ending in `<|im_end|>`; no tool response or system text is supervised (re-audited for the new set, §3). | Not a cause. |
| multi-turn formatting | Rendered exactly as rollouts: Qwen template, raw `<tool_call>` turns, real tool observations. | Not a cause; the format matches inference. |
| final-answer supervision | Oracle answers are validator stubs: "not found." (for *What does HTTP 404 mean?*), "Booked.", "Done.", "8 entries.", a bare e-mail address. | Terse, low-information answers. They also teach that after the calls the answer is just a fragment, consistent with E's "The ticket reference is em-4305" shortcut. |
| optional parameters | Oracle calls omit optionals the user did not ask for (correct for the environment). There are few examples where a user-specified optional *must* be passed. | BFCL `missing_optional` errors appear in E (12 on dev); E's low invented-filter rate is partly "drops optionals". |
| repeated tool-call patterns | Identical consecutive calls occur 40 times, **all** right after an error (G1/G6 retries); never after a success. | Retry was learned. The looping on successes is not copied from the data; it follows from the call-heavy prior plus no stop examples. |
| incorrect refusals | 6 "no suitable tool" demos and 6 permanent-failure demos (an honest "can't"). | Refusals fell to 0–3% (good). Not a cause of over-calling, but E2-style refusal demos must stay a minority. |

**Conclusion:**
- The over-calling is a **data-composition effect**: too few no-tool decisions, call-dominated loss and long-chain over-representation.
- Masking and formatting are correct.
- The stub final answers are a secondary quality problem.

## 2. The balanced set

- **Tool-using and clarification demonstrations:** up to 540 per mixture, by family quota.
  - single step (A1, A2, D1, D2, H1, H2): 90;
  - semantic arguments (B1–B5): 110;
  - multi-step dependent calls (C1, C2, C3): 130;
  - transient recovery (G1, G6): 80;
  - other recovery and permanent failure (G2, G3, G5): 60;
  - defaults, clarification and optional omission (F1, F2, F3): 70.
- **Direct answers with all 15 tools in the prompt:** 135 (in the 30% mixture).
  - The 20 train-template E1 questions, now with natural answers.
  - 50 hand-written factual questions and 110 generated simple-arithmetic questions, written for P4-E. Arithmetic is valid without the calculator: the environment's B2 family lists mental arithmetic as an alternative path.
  - All are disjoint from the E1 dev/holdout items and phrasings (explanations, language tasks) and from every general-suite prompt (asserted).
- **"No suitable tool" (E2):** 45, i.e. 25% of the no-tool set. Capped so the set does not teach refusing.
- **Natural final answers:** 88 stub answers rewritten from the trajectory's own values (E1 20, F3 25, C3 25, G2 10, D2 8). Each was re-validated in the environment; none failed.
- **Validation:** every demonstration is executed in a fresh `ToolEnv` and kept only if `validate_task()` succeeds. 0 failures.
- **Mixtures:** three nested 600-row mixtures (train 570 / val 30). The no-tool set of a lower share is a prefix of the higher one, so the mixtures differ only in the tool vs no-tool trade.

| mixture | no-tool | clarification | opens with a tool call | ≥ 2 calls | call-token share of loss | mean tokens |
|---|---|---|---|---|---|---|
| original (P4 arm E) | 12 / 218 (5.5%) | 5 | 91.7% | 44% | 81.5% | 3,667 |
| mix10 | 60 / 600 (10%) | 25 | 85.8% | 37.5% | 77.5% | 3,656 |
| mix20 | 120 / 600 (20%) | 22 | 76.3% | 33.8% | 75.7% | 3,633 |
| mix30 | 180 / 600 (30%) | 19 | 66.8% | 29.2% | 73.4% | 3,608 |

The share of no-tool *tasks* in the environment's dev split is 8.3% (E1/E2), or 16.7% counting the clarification (F2) and permanent-failure (G5) families. 10–30% therefore brackets it. No share was assumed best: the share is chosen on dev (P4E-B).

## 3. Audits

- **Split contamination:**
  - 0 dev, holdout or confirmatory templates;
  - 0 prompts identical (after normalisation) to any dev, holdout or confirmatory prompt;
  - direct-answer questions: 0 overlap with the E1 dev/holdout items and 0 with the general suite (GSM8K, IFEval, NQ-Open prompts).

  69 prompts are shared with the Phase 4 demo pool, which is also training templates.
- **Duplicates:** exact duplicates (same prompt and same oracle trajectory) were dropped, 46 in total. B1 (unit conversion) has only 11 distinct tasks, so its quota was reduced and the difference moved to B4.
- **Conflicting labels:**
  - Direct-answer items are deduplicated by prompt, so one question has one answer.
  - Repeated tool-task prompts (e.g. C1 has 10 phrasings per template) come with different synthetic worlds, hence different tool observations and answers. These are state-dependent, not conflicting.
- **Masking audit** (all 1,800 rows):
  - 4,118 supervised spans, all ending in `<|im_end|>`;
  - 0 spans containing tool-response or system text;
  - 0 labels differing from their input tokens.

## 4. Confirmatory task set (frozen before any P4-E training)

[`scripts/p4e_build_confirm.py`](../scripts/p4e_build_confirm.py) generates 402 tasks with the Phase 3 holdout layout and the held-out templates (core t3 × 8; unseen families × 30; unseen tools × 30) under a fresh seed (6101). Sha `df626664…`, manifest `data/manifests/derived/p4e_confirm.json`.

- **New:** every task has a new synthetic world (0 worlds shared with Phase 3) and new values.
- **Shared with earlier sets:** 161 of 402 prompts are word-for-word Phase 3 holdout prompts, from families with few phrasings. 0 are shared with train or dev.
- **The templates themselves** were evaluated, never trained on, in Phases 3–4, and the Phase 4 failure analysis looked at holdout traces.

This set is therefore **partially independent**: new instances of known held-out templates. Results on it are reported as confirmatory-instance evidence with that caveat, and it is used once, after selection.
