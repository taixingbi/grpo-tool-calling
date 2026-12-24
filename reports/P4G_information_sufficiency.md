# Phase 4-G — Information-sufficiency framework and how reliably it can be inferred

## Framework

At each decision point, exactly one of five actions is correct:

| Action | Meaning | Typical evidence in the observable state |
|---|---|---|
| ANSWER | the information available is sufficient and every requested action is done | the results so far answer the request; a requested write has succeeded |
| CALL | more information or an execution step is needed, and an available tool can provide it | an id or value referenced in a result that hasn't been fetched yet; a requested action not yet executed |
| CLARIFY | a required input must come from the user | a required tool argument has no source in the request or any result |
| RETRY | a recoverable execution failure occurred | the last error has `retryable: true` and its result is still needed |
| TERMINATE_FAILURE | the task can't be completed with the available tools or budget | a non-retryable error on the only route; no tool provides the capability; the budget is exhausted |

These are three different conditions:
- **"The last call succeeded"** is a property of one observation.
- **"Information is sufficient"** is a property of the history relative to the request.
- **"The task is complete"** additionally requires every requested *action* to be done.

The framework separates them: an ok result can leave the state INSUFFICIENT (a search that found the email but not its body), or SUFFICIENT_PENDING (the on-call person is known but the incident is not reassigned yet).

**Observable state** (`ObsState` in `src/controller/sufficiency.py`):
- the user request;
- the tool definitions, including required arguments;
- every previous call with arguments and its observation (result, or error code, message and retryable flag);
- the calls and turns used and remaining.

Completed and unresolved requirements are not given explicitly. They must be *inferred* from that state, which is exactly what the judge is asked to do.

**Excluded from every deployable controller:** validators, oracle and alternative trajectories, gold answers, family ids, failure plans and generator metadata. The oracle labels used below (and by C4) come from the hidden spec. They are a diagnostic labeler, not a method.

## Oracle labels (for measurement only)

At a decision point, the labeler matches the executed calls one-to-one against each simulated reference path (`scripts/p4g_root_cause.state_after`):
- **Cleaned paths:** transient-error attempts and corrected invalid steps are dropped; expected-failure steps (NOT_FOUND) are kept.
- **Acceptable decisions:**
  - COMPLETE → ANSWER (also CALL for an optional extra step of the reference path);
  - otherwise → CALL, or RETRY after a retryable error;
  - clarify, no-tool and permanent-failure tasks get CLARIFY, ANSWER/TERMINATE_FAILURE and TERMINATE_FAILURE respectively.
- **Sanity check:** on all 1,956 reference trajectories, the labeler never disagrees with the reference trajectory's own decisions (0 C4 objections).
- **Limitation:** the labels are approximate where a task can be solved by paths the reference set doesn't list.

## Can sufficiency be inferred reliably from observable state?

### 1. By the policies themselves

Stop/continue decisions vs the oracle, at every decision point, C0 runs:

| Policy | P4-F confirm (seen-style templates) | P4-G confirm (new templates and tools) | P4-G dev |
|---|---:|---:|---:|
| s20w | 85.3% (n = 1,101) | **48.1%** (n = 1,198) | 50.8% |
| T3s43 | 84.9% (n = 1,032) | **77.1%** (n = 716) | 68.9% |

On P4-G confirm, s20w's errors are dominated by "oracle: stop, policy: continue" (553 of 1,198 points). These are the loops: repeats after the report is ready, polling a finished job, and re-querying after the answer is in hand. T3s43 errs in both directions:
- "stop, continue" in 87 points;
- "continue, stop" in 77 points, i.e. premature stopping.

**Both policies are good at this on familiar templates and degrade on new ones.** s20w degrades to roughly coin-flip level.

### 2. By a frozen external judge (C2/C3)

The judge is base Qwen2.5-1.5B-Instruct, prompted with the framework.

| Judge decisions vs oracle | P4-G confirm C2 | P4-G confirm C3 | P4-G dev C2 | P4-F confirm C2 |
|---|---:|---:|---:|---:|
| Consults | 1,020 | 463 | 663 | 931 |
| Exact 5-way accuracy | 38.5% | 26.8% | 36.5% | 40.2% |
| Stop/continue accuracy | **56.7%** | 34.6% | 56.4% | 42.1% |
| Objections | 473 | 252 | 296 | 454 |
| Objection precision (the proposal really was wrong) | **34.3%** | 14.3% | 34.8% | **4.2%** |
| Wrong proposals not objected to | 411 | 87 | 272 | 107 |

C3 consults only at the first call and at answers, where most proposals are correct; that explains its lower precision.

Confusion on P4-G confirm (C2, oracle → judge), most frequent first:

| oracle → judge | n |
|---|---:|
| CALL → ANSWER | **353** |
| ANSWER → ANSWER | 276 |
| TERMINATE_FAILURE → TERMINATE_FAILURE | 112 |
| ANSWER → TERMINATE_FAILURE | 102 |
| TERMINATE_FAILURE → ANSWER | 51 |
| CALL → TERMINATE_FAILURE | 50 |
| CLARIFY → ANSWER | 33 |
| RETRY → ANSWER | 22 |
| ANSWER → CALL | 17 |
| CALL → CALL | 1 |

- **The judge almost never says CALL** (18 times in 1,020 consults). It treats "a result came back" as "enough to answer". That is exactly the confusion the framework separates and the prompt warns about.
- **It never says CLARIFY or RETRY correctly.**
- **On the P4-F confirm set, 96% of its objections are wrong.**

### 3. By deterministic rules

These cover only the objectively decidable part: an identical repeat of a successful read, a repeat of a non-retryable error, the retry limit, the schema and the budget.
- **Offline:** first-intervention precision is 97.7% on recorded traces, and 0 necessary calls are blocked on 3,830 reference calls.
- **Live:** blocks on P4-G confirm almost always hit repeats that would have returned identical results. The harm cases come from what the policy does *after* a block (P12), not from wrong blocks.

### Answer

- **The objectively verifiable part of sufficiency can be inferred reliably from observable state.** That means "this exact call already returned its result", "this error is permanent" and "the budget is spent", and deterministic rules do it.
- **The semantic part can't be inferred reliably at this model scale.** That means "do the results so far answer the request, and is every requested action done?":
  - the frozen 1.5B judge reaches 57% stop/continue accuracy with 34% objection precision on independent tasks;
  - s20w's own implicit decision is at 48%;
  - only T3s43, trained on termination, reaches 77%.

  A larger or trained judge might do better. Both are outside this phase: no model-size upgrade and no training.
