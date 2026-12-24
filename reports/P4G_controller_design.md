# Phase 4-G — Controller design

- **Code:**
  - `src/controller/sufficiency.py`: the decision space, observable state, guard, judge prompt and oracle labels;
  - `src/controller/harness.py`: the controlled episode loop;
  - `scripts/p4g_rollout.py`: the CLI;
  - `scripts/p4g_bfcl_mt_guard.py`: the guard for BFCL multi-turn.
- **Status:** every controller was fixed before the live window (D-061). No controller was tuned, and no model weights were changed.

## Intervention points and channel

The controller sees the policy's **proposed** action at each turn, before it is executed.

| Effect | What the policy sees next | Budget accounting |
|---|---|---|
| **BLOCK** a proposed call (C1 guard) | its own call, then a tool message `{"error": {"code": "CONTROLLER_BLOCKED", "rule", "message", "retryable": false}}` | The call never reaches the environment and does not use the tool-call budget (10). The turn counts against `max_turns` (8). |
| **OBJECT** to a proposal (C2/C3/C4) | the proposal is discarded; a user-role note `[Assistant check] …` is appended; the policy decides again in the same turn | One extra policy generation, counted as overhead. At most 1 objection per turn and 3 per episode, and the policy's second proposal is accepted (soft veto). |
| **Final-turn rule** (C1) | a call proposed on the last allowed turn is blocked ("reply now") | One extra generation to answer. In C0 such a call always ends in `max_turns` failure. |

The objection notes are generic, so no hidden information can flow through them. There are five notes, one per (proposal, decision) mismatch:
- the information looks sufficient, so reply;
- something seems to be missing from the user, so ask;
- the task may be impossible or the error permanent, so say so;
- the task doesn't look complete, so continue;
- the error looks temporary, so retry.

The judge's free-text reason is **not** forwarded to the policy.

## C0: no controller

Frozen s20w (or T3s43) in the controlled harness with the controller off. On scripted episodes it reproduces `src/environment/rollout.run_episode` exactly: identical messages and validation on 64 P4-G dev and 134 P4-F confirm tasks, 0 mismatches. The live C0 runs reproduce P4-F: s20w on P4-F confirm scores 55.2% here vs 55.7% in P4-F w2.

## C1: deterministic guard (observable state only)

Rules are checked in order on each proposed call. The first that fires blocks the call.

| Rule | Fires when | Exemptions (legitimate repeats are never blocked) |
|---|---|---|
| `unknown_tool` | the tool name is not in the tool list | none |
| `missing_required` | a required argument (from the tool schema) is absent or empty | none |
| `duplicate_success` | an identical call (same tool, same canonical arguments) already succeeded | the earlier result is non-final ("running", "pending", "queued", "in progress", "processing", "not ready", "check again", "try again later"), i.e. polling; or a state-changing call succeeded since then (tools not named get_/search_/query_/list_/lookup_/check_/find_/read_/fetch_/calculate/convert_ are treated as writes); pagination or any argument change is not identical |
| `repeat_after_permanent_error` | the identical call last failed with `retryable: false` | none: repeating a deterministic failure cannot succeed |
| `retry_limit` | the identical call failed with a retryable error on each of the last 3 attempts | 1st–3rd retries of a transient error are allowed |
| `call_budget` | the environment call budget is used up | none |
| `final_turn` | a call is proposed on the last allowed turn | the policy gets one generation to answer |

C1 never blocks an answer. It also can't detect unnecessary first calls, missing user information or premature termination. Those need semantic judgement.

## C2: prompt-based information-sufficiency controller

- **Judge model:** frozen **base Qwen2.5-1.5B-Instruct**, pinned revision `989aa79…`, served by a separate vLLM instance on the same GPU at 0.40 memory, greedy, up to 96 output tokens.
- **Why a different model:** using the policy to judge itself would reuse the biases that s20w and T3s43 were trained into. A general instruct model of the same size keeps the comparison fair (no model-size upgrade).
- **Judge input:** built from `ObsState` only. Nothing from the hidden spec is included (tested in `test_c2_soft_veto_and_c3_consult_points`).
  - the user request;
  - the tool list, as `name(required args): description`;
  - the numbered history of calls with arguments and their observations (results truncated to 280 characters; errors with code, message and `retryable`);
  - the budget used;
  - the proposed action;
  - the five decision definitions, with the explicit reminder that "a tool call that succeeded does not by itself mean the request is complete".
- **Output:** JSON `{"decision", "reason"}`. If it can't be parsed, there is no objection, and parse failures are counted.
- **Consulted at:** every proposed action, both calls and answers.
- **Compatibility:**
  - a CALL proposal draws an objection when the decision is ANSWER, CLARIFY or TERMINATE_FAILURE;
  - an ANSWER proposal draws an objection when the decision is CALL or RETRY;
  - all other combinations are accepted.

## C3: hybrid

C1 handles everything objectively verifiable: repeats, error retryability, schema and budget. The judge is consulted **only** on:
- the first call proposal (should a tool be used at all?);
- every answer proposal (is the task complete?).

Mid-trajectory call proposals are not judged. That roughly halves judge calls compared with C2 and keeps the judge away from continuation decisions, where the root-cause analysis shows continuation is what matters.

## C4: oracle diagnostic (not deployable)

C1 plus a decision from the hidden task state at every proposal, with the same notes and caps as C2:
- state labels come from one-to-one matching against the simulated reference paths (`scripts/p4g_root_cause.state_after`);
- transient-error attempts and corrected invalid steps are removed from the reference paths, and expected-failure steps such as NOT_FOUND are kept;
- optional extra steps of the reference trajectory are not objected to.

C4 estimates how much perfect sufficiency **decisions** could help through this intervention channel. It does not supply arguments or content, so it is not an upper bound on task success in general.

## CPU verification before the live window

- **Reference trajectories:**
  - Across 1,956 tasks (P3 full, P4-F confirm, P4-G dev and confirm), neither C1 nor C4 intervenes on any oracle trajectory.
  - C1 blocks no necessary call. The 134 calls it would block in *alternative* reference trajectories are redundant steps the validators tolerate: a second identical call after a permanent failure (84), and identical re-reads in H2 "repeat" alternatives (50). Each of these returns the same observation as before (`P4G_offline_replay.md`).
- **Polling:** k identical `get_report_status` calls are never blocked, and a fresh episode restarts the poll counter (`test_guard_blocks_duplicate_success_but_not_polling`).
- **BFCL MT guard:** blocks the 2nd and 3rd consecutive identical step, ends the turn, and keeps blocked responses out of the scored `result` (`test_bfcl_mt_guard_blocks_identical_consecutive_steps`).

## BFCL multi-turn variant (C1-MT)

In BFCL, 515 of s20w's 589 force-quits are a single call repeated 10 or more times. Results there are free-text strings, and read versus write can't be told apart from the tool names. So C1-MT uses one rule only:
- **Block:** a step whose call list exactly equals the previous step's call list in the same user turn is not executed, and the model is told so.
- **Turn end:** after 2 blocks the turn ends.
- **Scoring:** blocked responses are removed from `result`, so the official scorer re-executes only what actually ran.

C2/C3 were not run on BFCL; that is a limitation.
