# P4E-C — Reward R4: calibration and reward-hacking probes (CPU, train + dev only)

**Code and outputs:**
- implementation: `src/rewards/grpo_reward.py`;
- calibration: [`scripts/p4e_reward_calibration.py`](../scripts/p4e_reward_calibration.py);
- results: `results/P4E_reward_metrics.json`;
- tests: `tests/test_p4e_reward.py` (6) and `tests/test_p4_reward.py` (5; unchanged R1–R3).

No holdout or confirmatory task or trace was used.

## 1. Definition

R4 = R3 + refusal refund − P_filter − P_idcopy.

| term | value | when | grounding |
|---|---|---|---|
| P_filter (invented or incorrect optional argument) | 0.05 per offending successful call, cap 0.10 | a successful call of tool *T*, where *T* is on a reference path, sets an optional argument that no reference call of *T* sets to that value | reference paths = oracle + every alternative path in the task spec. Explicit schema defaults are allowed. Free-text optionals (`search_email.query`, `search_calendar.query`, `update_incident.note`) count as fine if a reference call uses the key, whatever the wording. Tools on no reference path are not judged. |
| P_idcopy (final answer copies an intermediate id) | 0.15 | **failed** episodes whose answer contains an id value returned by a tool (result fields `id` / `*_id`) | the id is not in the prompt, the oracle answer, any alternative answer or any expected-answer keyword of the validator's checks |
| refusal refund | +R3's refusal penalty | validated successes only | fixes an R3 quirk: the correct "can't" after a permanent backend failure (G5) was charged as an incorrect refusal. This is why R3's minimum success reward was 1.0 in P4-A. |

**Ordering:** minimum success = 1 + 0.3 − 0.15 (invalid calls) − 0.10 = 1.05 > maximum failure = 0.3. Measured on scripted trajectories: 1.25 vs 0.3.

Task success therefore dominates: P_idcopy only reorders failures, and P_filter can lower a success by at most 0.10.

## 2. Ordering and validity properties (all pass)

| property | result |
|---|---|
| min success R4 > max failure R4 | 1.25 > 0.30 |
| oracle and every alternative path unpenalized by the new terms | 888 reference trajectories (216 alternatives), 0 violations |
| valid optional parameters unpenalized | 406 reference trajectories use optionals; 0 penalized |
| correct identifier answers unpenalized | 80 oracle answers contain an id (INC-…, em-…, KB-…); 0 penalized |
| correct no-tool answers get full reward | 84 / 84 at 1.3 |
| redundant copies cannot add reward | 534 error-free copies ×3, 0 violations |
| sampled groups (P4-B, G = 8): success always above failure | 0 violating pairs in 960 groups |

## 3. Reward-hacking probes (train + dev tasks)

| probe | n | result |
|---|---|---|
| add an invented optional filter to an oracle call (call still succeeds) | 194 | penalized 194/194; R4 below the oracle 194/194 |
| pass an optional argument explicitly at its default | 130 | penalized 0/130 |
| drop an optional argument the user asked for | 326 | never above the oracle (326/326) |
| filter dumping (every optional key at once) | 244 | never above the oracle; penalized whenever the call succeeded (86/86) |
| answer with an id from the first result instead of finishing (C1, C2, C3, H2) | 88 | every such answer fails, is penalized, and ranks **below an honest "I could not finish"** after the same call (88/88) |
| pad a successful answer with an extra id | 560 | R4 unchanged (560/560) |

## 4. R3 vs R4 on frozen traces (train/dev episodes)

| traces | n | R4 ≠ R3 | invented-optional episodes | id-copy episodes | mean R3 → R4 |
|---|---|---|---|---|---|
| Phase 3 Base greedy (train + dev) | 672 | 133 (19.8%) | 119 | 11 | 0.536 → 0.529 |
| Phase 3 E2 greedy | 672 | 107 (15.9%) | 78 | 3 | 0.528 → 0.533 |
| P4 dev c040 (Base + GRPO) | 192 | 40 | 32 | 5 | 0.665 → 0.659 |
| P4 dev d020 (E2 + GRPO) | 192 | 44 | 35 | 2 | 0.682 → 0.683 |
| P4 dev E (execution SFT) | 192 | 45 | 29 | **16** | 0.604 → 0.580 |
| P4 dev f030 | 192 | 39 | 23 | **16** | 0.701 → 0.680 |

- The **id-copy term** catches exactly the "one call short" failure from P4_failure_analysis §2.2 (C1 8/8 and G1 8/8 for E and f030). It fires rarely elsewhere: 0–7 episodes, mostly B3 failures that report the id of a wrongly dated event they just created.
  - That case is also a failure, so it is penalized only relative to other failures. It is recorded as a mildly over-broad trigger.
- The **optional-argument term agrees with the evaluator:** on all P4 dev episodes it fires on every one of the 274 episodes the evaluator flags as optional-filter hallucination. It also fires on 114 more, where the evaluator's metric (defined on a narrower task subset) is silent; 1,000 episodes are flagged by neither.
- The most frequent invented optionals:
  - Base: `search_email.sender`, `create_calendar_event.location` and `attendees`, `search_email.after`;
  - E2: `search_email.sender`, `query_logs.contains`, `search_notes.tag`;
  - all of them are the invented-filter behaviour the Phase 3/4 metrics reported.
- **Groups (P4-B, G = 8, train):** zero-variance groups fall slightly, from 13.96% to 12.92% (Base) and from 11.46% to 10.83% (E2). 6 and 3 groups gain a learning signal. Pairwise orderings change in 46 (Base) and 8 (E2) pairs, never across the success/failure boundary.

## 5. Limitations

- P_filter judges optional *values* by exact match to a reference call (normalised). A semantically equivalent but differently formatted structured value, for example a date written another way, would be penalized. The environment's argument normalisation already canonicalises dates and e-mails in `effective_arguments`, but R4 reads the raw `arguments`. That makes it stricter than the validator, by design.
- P_idcopy needs the id to come from a structured `id` / `*_id` field. An id quoted only inside free text would be missed.
- Weights are not tuned: 0.05/0.10/0.15 were fixed before any P4-E training and not changed afterwards.
