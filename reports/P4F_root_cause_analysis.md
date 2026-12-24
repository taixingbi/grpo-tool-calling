# P4-F — Root cause analysis (P4F-A, CPU only)

**Question.** s20w (balanced Execution SFT, P4-E) does well inside the executable environment, yet it over-calls on external benchmarks:
- on BFCL multi-turn, 589 of 800 runs are force-terminated (E2: 19);
- on GSM8K with tools offered, it calls a tool on 50 of 50 prompts (E2: 7 of 50, three of them malformed blocks).

Is this the model weights or the harness?

**Data used:** the Phase 4-E final-window outputs (w4). BFCL multi-turn calls were replayed through the safe sidecar to recover the tool responses each step saw (`scripts/bfcl_mt/sidecar.py`; execution is deterministic). Scripts are in `scripts/p4f_metrics.py`. The ad-hoc replay and distribution checks are described below and reproduce from the committed scripts and data.

## 1. Harness, template and masking: ruled out

| check | result |
|---|---|
| BFCL multi-turn loop | follows BFCL's `inference_multi_turn_prompting`: generate, decode (Qwen FC semantics), end the turn when no call is decoded, otherwise execute and append each result as a `tool` message; force-quit after 20 steps. E2, base and d020 run through the same loop with 19, 4 and 16 force-quits (P4-E w4 / Phase 4 w6). |
| tool-response rendering | BFCL, the environment and the training data all use the native Qwen2.5 template: `tool` messages become `<tool_response>` blocks inside a user turn. |
| train vs inference template | 180 assistant turns of oracle trajectories in both prompt formats: the training sequence's prefix is token-identical to the inference prompt, and supervision starts exactly at the generation point (0 mismatches). |
| server-side template | none: the drivers render prompts locally and call `/v1/completions` with the raw string. |
| end of turn / EOS | every environment generation ends with `finish_reason = stop`: 582/582 turns for s20w, 633/633 for gs030. No truncation. Every supervised span in the training data ends with `<|im_end|>`; P4-F audited 4,472 spans with 0 leaks. |
| loss masking | assistant tokens only. Tool responses, prompts and the system prompt are masked; verified on decoded spans. |
| harness creating repeats? | no. The model emits the repeated call itself; the harness only executes it. |

The failures come from the policy (the weights), not from the inference stack.

## 2. BFCL multi-turn: termination failure

**s20w force-terminated runs** (589 of 800; gs030 640):
- 431 end in the first user turn of the scenario.
- In 515, a single call (tool + arguments) is repeated ≥ 10 times. Only 23 are mostly distinct calls.
- Replaying all force-quit runs through the sidecar, s20w's step transitions are:
  - an identical call after an **error**: 4,668;
  - an identical call after a **successful** result: 4,266;
  - a new call after success: 2,144; after an error: 702.
- gs030: 5,332 / 4,316 / 2,357 / 795. GRPO made it slightly worse.
- E2 (19 force-quits) shows the same pattern only rarely.

**Examples:**
- `find(name="test")` returns three matches, and the model calls it again 20 times.
- `cd(folder="document")` fails with "No such file or directory", and the identical `cd` is retried 20 times.

**Training distribution behind it** (s20w's 950 training rows, decoded):

| prompt condition | rows | assistant turns after a tool response |
|---|---|---|
| environment system prompt | 570 | 737: after success 405 answer / 213 call; after error **69 identical retries**, 18 new calls, 32 answers |
| Qwen default (no project system prompt, the BFCL condition) | 380 (xLAM / When2Call replay) | **0** |

- In BFCL's prompt condition the model never saw a tool response followed by an answer.
- What it learned about post-response behaviour comes entirely from the environment demonstrations, where most post-error actions retry the identical call. That is correct there, because environment errors carry `"retryable": true`.
- BFCL errors ("No such file or directory") are permanent. Without the environment's cues, the model retries them indefinitely and does not recognise a successful result as sufficient.

## 3. GSM8K with tools offered: invocation and tool-selection failure

The prompts are the environment system prompt plus the 15 environment tools plus the word problem. Single-turn scoring counts any call as a failure.

| model | no call | `search_email` | `calculate` | other |
|---|---|---|---|---|
| E2 | 43 | 2 | 2 | 3 (malformed blocks) |
| s20w | 0 | 36 | 13 | 1 (`get_email`) |

- The `search_email` queries are nouns from the problem ("rides", "tooth", "lion", "Steve", "cards"), so the tool is unrelated to the request.
- **Cause:** in s20w's environment-format training data, the 133 direct-answer prompts are at most 13 words long (median 6). The 437 prompts whose first action is a call have a median of 11 words, and GSM questions a median of 63.5. The model associates a long, entity-rich request with "look it up".
- The 13 `calculate` calls are a defensible tool choice. The single-turn suite cannot credit them, so P4-F adds an *executed* GSM8K-with-tools evaluation (`data/processed/p4f/gsm_tools_tasks.jsonl`), where a `calculate` call can still lead to a correct answer.

## 4. Inside the environment (dev, 192 tasks)

| model | correct termination (tool-required, n = 152) | premature termination | force termination | identical re-call after success | calls / episode |
|---|---|---|---|---|---|
| E2 | 48.0% | 52.0% (mostly refusals) | 0% | 0/4 | 0.70 |
| s20w | 54.6% | 17.8% | 14.6% | 18/164 (11.0%) | 2.22 |
| gs030 | 61.8% | 9.9% | 17.2% | 65/203 (32.0%) | 2.57 |

The same repeat-after-success habit is visible in the environment, and GRPO tripled it (D-056's over-calling regression).

## 5. Failure taxonomy

| class | evidence | main source |
|---|---|---|
| 1. tool selection | `search_email` for math (36/50); unrelated BFCL tools rarely | invocation prior (see 2) |
| 2. invocation decision | GSM8K with tools 50/50 calls; env no-tool unnecessary calls 33–38% | direct-answer data too short and narrow (§3) |
| 3. termination decision | BFCL force-quits 589/800; identical re-calls after success (4,266) and after permanent errors (4,668) | no post-response supervision in the BFCL prompt condition; retry demonstrations only (§2) |
| 4. semantic arguments | inside the environment semantic accuracy is ~91–93% on the confirm set; not the driver of the external failures | — |
| 5. general reasoning | GSM8K without tools is unchanged (78.5% vs E2 75.5%) | not affected |
| 6. harness / template | none found (§1) | — |

## Implications for P4F-B

The corrective data must:
1. include post-response decisions (answer after a sufficient result; stop or change approach after a permanent error) in the BFCL-like prompt condition as well as in the environment condition;
2. separate retryable from permanent errors (G1/G6 retry versus G5/G3/G2 stop or fix);
3. include long, entity-rich questions that are answered directly with tools available (GSM8K *train* worked solutions);
4. keep the execution demonstrations (replay) so that the multi-step and retry gains survive.
