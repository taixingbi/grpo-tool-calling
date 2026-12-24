# Phase 4-H — P4H-A: semantic failure analysis (CPU only, existing traces)

**Script:** [`scripts/p4h_failure_analysis.py`](../scripts/p4h_failure_analysis.py). **Output:** [`results/P4H_failure_analysis.json`](../results/P4H_failure_analysis.json) (aggregates only). No inference was run.

**Inputs** (rollouts that already existed before P4-H):

| Distribution | Checkpoints | n per checkpoint |
|---|---|---:|
| P4-F confirm, env format | Base, E2, d020 (Phase 4 arm D, E2 + GRPO), s20w, T3s43 | 402 |
| P4-F confirm, plain format | same | 402 |
| P4-G dev / confirm, C0 (no controller) | s20w, T3s43 | 192 / 288 |

The P4-F confirm set shares most templates with the P3 holdouts, so it is a familiar distribution. P4-G is text-independent of every earlier set.

## Method

**Schema validity is measured separately from semantic correctness:**

- **Schema-valid call:** the environment accepted the arguments (no `INVALID_*` / schema error).
- **Semantically correct call:** schema-valid, and every non-free-text argument equals the best-matching reference step (oracle or alternative), with no value-bearing optional argument invented. Defaults are applied before comparison.

**Labels.** Each episode gets every semantic label that applies (the 12 classes of the brief). Each failed episode also gets one primary label: the first match in a fixed priority order, or "non_semantic" for failures such as repeats, budget exhaustion and refusals (the P4-G taxonomy covers those).

**Caveat.** The labeler is heuristic. It uses the hidden reference paths offline only. A valid solution that differs from every reference path can be mislabelled.

## 1. Schema validity is high; semantic correctness is not

Share of calls to reference tools.

| Distribution | Checkpoint | Success | Schema-valid calls | Semantically correct (of valid reference calls) |
|---|---|---:|---:|---:|
| P4-F env | Base | 36.1 | 82.4 | 63.5 |
| | E2 | 30.8 | 92.9 | 60.3 |
| | d020 | 38.1 | 89.2 | 61.5 |
| | s20w | 55.7 | **95.4** | **55.1** |
| | T3s43 | 51.5 | 82.0 | 66.2 |
| P4-F plain | s20w | 54.0 | 82.7 | 53.2 |
| | T3s43 | 47.8 | 90.1 | 60.9 |
| P4-G confirm | s20w | 20.5 | 83.5 | 64.9 |
| | T3s43 | 44.8 | 91.4 | 64.8 |

- **Validity does not mean correctness.** s20w has the highest schema validity on P4-F env (95%) and the lowest semantic correctness (55%). Every checkpoint loses 25–45 pp between "valid" and "right".
- **Execution SFT did not fix argument semantics.** Training raised task success mostly through invocation and continuation. Semantic correctness of the reference calls stayed near 55–66% for every checkpoint and distribution.

## 2. Semantic labels on failed episodes (counts)

| Distribution: checkpoint | failed | missing req. | missing sem. optional | invented optional | wrong value | date / tz | aggregation | fabricated id | intermediate misuse | guessed instead of asking | unnecessary clarification | read / write | final answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P4-F env: Base | 257 | 0 | 24 | 15 | 22 | 12 | 0 | 41 | 0 | 8 | **92** | 4 | 26 |
| P4-F env: E2 | 278 | 0 | 32 | 9 | 32 | 18 | 0 | 29 | 0 | 4 | **58** | 1 | 37 |
| P4-F env: d020 | 249 | 0 | 26 | 9 | 36 | 25 | 0 | 33 | 0 | 4 | **68** | 0 | 41 |
| P4-F env: s20w | 178 | 0 | 38 | 25 | 11 | 30 | 8 | 23 | 9 | 8 | 0 | 0 | 34 |
| P4-F env: T3s43 | 195 | 1 | 25 | 10 | 11 | **39** | 12 | 24 | 8 | 8 | 2 | 0 | 31 |
| P4-G confirm: s20w | 229 | 0 | 0 | 10 | 23 | 3 | 7 | **65** | 0 | **24** | 0 | 20 | 28 |
| P4-G confirm: T3s43 | 159 | 0 | 0 | 4 | 15 | 4 | 6 | **45** | 1 | 0 | 8 | 14 | **44** |

The multi-label counts overlap; the primary labels are in the JSON. Observations:

1. **Missing required arguments are almost never the problem** (0–1 per set). Models fill the schema; they fill it with the wrong *meaning*.
2. **Base, E2 and d020 ask unnecessary clarifying questions** on 58–92 failed tasks (P4-F env). Every task in this set gives all the information needed. s20w and T3s43 almost never do this.
3. **Date and time-zone errors grow with corrective SFT:** s20w 30, then T3s43 39 (P4-F env). They are T3s43's largest semantic class on the familiar distribution.
4. **Fabricated identifiers dominate on the independent P4-G set** (s20w 65, T3s43 45 of failed episodes). Examples: a tracking number that is not in the prompt or in any tool result, or an invented email id. Most come from P01 (shipment), P08 (notes) and P11 (transient). The model calls the final tool directly with a guessed id instead of first looking it up.
5. **"Guessing instead of asking" is a s20w problem:** it guesses on all 24 P4-G missing-argument tasks, while T3s43 asks on all of them. Unnecessary clarification is the mirror image: T3s43 asks on 8 P4-G answer-from-context tasks.
6. **Final-answer construction** is a large class for T3s43 on P4-G (44): every reference step was achieved but the answer check failed. Examples: an ETA given without the date, a holiday named wrongly, the report URL not repeated.
7. **Read-versus-write confusion appears on the new write families:** P02 assign and P10 note (s20w 20, T3s43 14). The model reads the incident and reports, but never writes.

## 3. By tool (P4-F env and P4-G confirm)

Calls / schema-valid share / semantically correct share. Tools with ≥ 15 calls.

| Tool | s20w (P4-F env) | T3s43 (P4-F env) | s20w (P4-G) | T3s43 (P4-G) |
|---|---|---|---|---|
| `create_calendar_event` | 47 / 0.92 / **0.19** | 46 / 0.98 / **0.31** | — | — |
| `query_logs` | 57 / 1.00 / **0.00** | 46 / 0.63 / 0.03 | — | — |
| `lookup_reference_data` | 38 / 1.00 / 0.08 | 25 / 1.00 / 0.04 | — | — |
| `search_email` | 149 / 0.99 / 0.28 | 90 / 1.00 / 0.56 | — | — |
| `query_metrics` | 96 / 1.00 / 0.55 | 87 / 0.60 / 0.77 | 127 / 1.00 / 0.54 | 28 / 1.00 / 0.30 |
| `get_shipment_status` (new in P4-G) | — | — | 133 / 1.00 / **0.00** | 56 / 1.00 / **0.00** |
| `update_incident` | 24 / 0.67 / 0.50 | 16 / 0.50 / 0.00 | 49 / 0.45 / 0.23 | 53 / 0.45 / 0.63 |

- **Free-form filters are where semantics fail.** `query_logs` filters and windows, `create_calendar_event` start times and time zones, and `search_email` date bounds and senders account for most errors.
- **`get_shipment_status` is never called with a correct tracking number on P4-G**, by either model. Every call is schema-valid and every value is invented.

## 4. Timezone (X2) erratum, reproduced

Erratum from P4-G (D-061): no model calls `convert_timezone`. The X2 tasks are solvable with `create_calendar_event`'s native `timezone` argument.

| P4-F confirm, X2 (n = 30) | Success | Event created | `timezone` given | `timezone` omitted | Called `convert_timezone` |
|---|---:|---:|---:|---:|---:|
| s20w, env | 29 | 30 | 29 | 1 | 0 |
| T3s43, env | **7** | 30 | **7** | **23** | 0 |
| s20w, plain | 25 | 30 | 29 | 1 | 0 |
| T3s43, plain | **4** | 30 | **4** | **26** | 0 |
| E2, plain | 30 | 30 | 30 | 0 | 0 |

**The P4-F regression on X2 is an omitted optional argument** (the default is the user's zone): a semantic-argument failure. It is not a failure to continue to an unseen tool. The P4-F reports keep their original wording, and this report does not repeat that interpretation.

## 5. Implications for P4-H

- **Targets:**
  - semantic, value-bearing optional arguments (time zone, date bounds, sort direction, page);
  - identifiers obtained from tools instead of invented;
  - clarification only when information is genuinely missing;
  - read-versus-write.

  These are the H01–H16 families ([P4H_dataset_design.md](P4H_dataset_design.md)).
- **Not targeted:** schema validity, which is already high.
- **Distribution dependence.** The two reference checkpoints fail differently on the familiar (P4-F) and independent (P4-G) sets. P4-H is therefore evaluated on two new, independent domains rather than on either earlier set.
