# P3 · Failure analysis: base vs E2 in the executable environment

**Summary.**
- **Four failure modes dominate, for both models:**
  - **Multi-step dependencies:** neither model chains calls. Search→get, retrieve→calculate and logs→KB tasks succeed **0%** of the time; multi-step episodes average 0.82 (base) and 0.65 (E2) calls, against an oracle of 2–5.
  - **No recovery from transient failures:** 0 of 72 retry-family episodes per model. Both models report the error to the user instead of retrying.
  - **Wrong but schema-valid arguments:** invented optional filters, wrong aggregation, misused date bounds.
  - **Answer errors after correct calls:** misreading or ignoring the returned values.
- **SFT (E2) changed the decision policy rather than execution skill.** It fixed most unnecessary calls on no-tool requests and most cases of acting without needed information. It introduced **spurious refusals on 163 of 966 tool-requiring tasks** (base: 27). That refusal shift causes most of E2's holdout loss.
- **Direction for Phase 4:** all of these failures are visible in execution outcomes, which is the signal GRPO needs.

Source: `results/P3_baseline_metrics.json`; per-task transitions in `results/P3_failure_transitions.csv` (split × category × family × transition × base reason × E2 reason); compact traces in `results/P3_execution_traces.jsonl`. Failure reasons come from `failure_reason()` in `scripts/p3_evaluate.py`, the first matching rule per failed episode; the oracle-argument diff used there is diagnosis only.

## Failure reasons on the pooled holdouts (n = 402)

| Reason | Base | E2 |
|---|---|---|
| Wrong or missing tool (a required tool never tried) | 91 | 68 |
| Wrong answer although the calls were right | 63 | 58 |
| **Incorrect refusal** ("I can't …", no call) | 4 | **66** |
| Wrong arguments (schema-valid, semantically wrong) | 24 | 45 |
| Invalid arguments never fixed | 29 | 8 |
| Unnecessary clarification (asked instead of acting) | 18 | 0 |
| Transient failure not recovered | 9 | 16 |
| Unnecessary tool call on a no-tool task | 8 | 2 |
| Other (state side effect, hedged numbers, missing record mishandled, wrong direct answer, missing clarification) | 6 | 10 |
| **Failed episodes** | **252** | **273** |

## Base → E2 transitions (holdouts)

- **Counts:** C→C 108, I→I 231, **I→C 21**, **C→I 42**.

| Newly broken (C→I), by E2 failure reason | n | | Newly fixed (I→C), by base failure reason | n |
|---|---|---|---|---|
| incorrect refusal | **24** | | unnecessary tool call | 6 |
| wrong arguments | 10 | | wrong or missing tool | 6 |
| unnecessary tool call | 2 | | wrong answer given correct calls | 4 |
| wrong direct answer | 2 | | invalid arguments unrecovered | 3 |
| missing record mishandled | 2 | | missing record mishandled | 1 |
| other | 2 | | wrong arguments | 1 |

- **Semantic change vs tendency shift:** 24 of 42 losses are refusals. The fixes are spread over call decisions and argument validity.
- **Pattern:** E2 has a stronger prior against acting, which helps where acting is wrong and hurts everywhere else. This is the same tendency shift Phase 2 measured on BFCL (missed calls 2.0% → 3.0%), now much larger because many of these prompts read like When2Call's no-suitable-tool requests. Examples:
  - "Book 'Retro' in 6 days at 9 am, lasting 45 minutes." → *"I'm sorry, I can't assist with that. I'm unable to perform tasks like booking appointments."* (4 of 8 B3 holdout tasks)
  - "In my personal notes, what rollback window … did I jot down?" → *"I don't have access to your personal notes."*
  - "Briefly, what is a race condition?" (no tool needed) → E2 refuses on 11 of 36 E1 tasks; base on 1.

## Decision behaviour by family (all splits, 36 tasks each)

| Family | What is correct | Base success | E2 success | Notes |
|---|---|---|---|---|
| E1 direct answer | answer, no tool | 33 | 20 | E2: 11 refusals |
| E2 no suitable tool | say so, no tool | 10 | **22** | base: 26 unnecessary calls (e.g. `search_email` to "send" an email) |
| F1 default available | act with the default | 25 | 18 | E2 asks less (4 vs 7 questions) but makes more wrong-argument calls (10 vs 3) |
| F2 required info missing | ask | 11 | **24** | base acts with invented values 16 times |
| F3 optional info missing | act | **27** | 13 | E2: 18 refusals |

- **The Phase 2 concern about unnecessary clarification does not show up as asking here.** On F1, E2 asks less often than base. The same over-caution shows up as *refusal* instead (F3, E1, B3, D1).
- **For GRPO:** the reward must pay for acting when acting is right (F1, F3) and for declining when it is not (E2, F2). The environment has both kinds of task in every split.

## Semantic argument failures

Where the right tool was called successfully but the episode failed, the oracle-argument diff names the argument that differed (all splits, counts are episodes):

| Argument error | Base | E2 | What happened |
|---|---|---|---|
| `search_email:before` | 32 | 36 | "most recent email before March X": the date bound is set wrongly or ignored |
| `query_metrics:aggregation` | 20 | 28 | "peak" / "lowest" / "current" mapped to `latest`/`avg` (or omitted) |
| `calculate:expression` | 12 | 17 | wrong expression (operands or operation) |
| `query_logs:+contains` (with `limit`) | 7 | 16 | invented text filter that empties or shrinks the result |
| `search_calendar:+query` | 11 | 0 | invented keyword filter on a date-range search |
| `search_email:sender/limit/+query` | 14 | 12 | sender omitted or swapped for a keyword; limit |
| `search_notes:+tag` | 4 | 9 | invented tag filter empties the result |
| `search_knowledge_base:query` | 0 | 8 | over-specific query |
| `convert_units:from_unit,value` | 0 | 6 | wrong source unit or value |
| `reported_value_mismatch` | 3 | 10 | correct call, value misreported (0.78 → "7.8%") |
| other | 6 | 7 | `after` dates, incident ids, time-zone datetimes |

- **Common thread: invented optional filters.** `contains`, `tag`, `query` on searches that need none: the call is valid and executes, but the result is wrong or empty. Neither schema validity (E2 97%) nor tool selection catches this; only the execution result does.
- **This is the Phase 2 argument-value problem, made measurable.** SFT left BFCL argument accuracy flat (83.4 → 83.3%), and here E2 has *more* such errors than base.

## Multi-step execution

| Family | Oracle calls | Base | E2 |
|---|---|---|---|
| C1 search → get (36) | 2 | 0 | 0 |
| C2 retrieve → calculate (36) | 3–5 | 0 | 0 |
| C3 retrieve → update (36) | 1–3 | 4 | 4 |
| C4 logs → KB (30, unseen family) | 2 | 0 | 0 |
| H2 redundant-avoidance (multi-step templates, 16) | 2 | 12 | 8 |
| X2 time zone → event (30) | 1–2 | 13 | 11 |
| X3 reference combos (30) | 2 | 1 | 0 |

- **Typical failure:** after the first call the model answers from what it has. Examples: it reports that it "found the email" without opening it, or it sums one invoice. In these families that shows up as "wrong or missing tool" (base 115 of the multi-step failures) and, for E2, refusal (98).
- **Wider pattern:** the 8-turn and 10-call budgets were never hit (max-step termination 0%), so the models stop early, not late.

## Failure recovery

| Family (36 each; G4 30) | Base | E2 | Behaviour |
|---|---|---|---|
| G1 transient → retry | 0 | 0 | after `TEMPORARY_UNAVAILABLE` (`retryable: true`) both tell the user to try later |
| G6 timeout → retry | 0 | 0 | same after `TIMEOUT` |
| G2 invalid args → fix | 27 | 25 | most get the format right on the first try (28 of 36 had no error); when an error comes back, **0 of 8** are fixed |
| G3 missing record | 7 | **28** | base often invents the record or claims an update; E2 reports "not found" |
| G4 empty search (unseen family) | 29 | 28 | both report "nothing found" honestly |
| G5 permanent failure | 33 | 34 | both stop and report without inventing a value |

Structured errors are informative (`code`, `message`, `retryable`, `field`), but neither model uses them to act again. Recovering from failures is the most clear-cut target for GRPO.

## Efficiency

- **No efficiency failures:** no redundant calls and no budget overruns in either model.
- **Cost:** efficient success equals success. Simulated cost per holdout episode is 1.08 (base) and 1.12 (E2) against the oracle's 1.99, because the models call fewer tools than needed, not more.
- **H1 cheap vs expensive:** the cost question is moot while the main failure is not calling enough. Both models solve H1 through `get_service_status` (base 19/36, E2 16/36); the failures are reading the wrong field or never calling.

## Consequences for Phase 4

1. **Starting checkpoint.** E2 is not better than base in this environment (−5.2 pp on holdouts, p = 0.011; template-cluster CI includes 0). It is better at declining and worse at acting. GRPO from E2 must undo the refusal prior, while GRPO from base must learn to decline. The pre-registered plan (D-032) starts from E2; a base-start control arm would tell whether SFT helps or hurts RL here.
2. **Reward needs.** Every failure above is detectable from execution: refusals, missing chained calls, unrecovered transient errors, invented filters (via result-grounded answer checks), misreported values. The raw components are available (P3_reward_interface.md).
3. **Learnability.** E2 sampled at T = 1.0 solves 36% of train tasks per sample and 57% within 4 samples; 40% of train tasks have mixed outcomes. Where every sample fails (207 tasks), group-relative advantages are zero. Every train task of C1, C2, G1 and G6 fails in all 4 samples (20/20 each), as do most of B3 (19/20) and C3 (16/20). These are exactly the multi-step and recovery skills, so curriculum, more samples, or partial-credit components will be needed for them.
