# Phase 4-H — P4H-B: contrastive SFT dataset design

**Code:**
- builders: [`scripts/p4h_build_data.py`](../scripts/p4h_build_data.py) (mixtures), [`src/environment/p4h_families.py`](../src/environment/p4h_families.py) (families), [`src/environment/p4h_tools.py`](../src/environment/p4h_tools.py) (domain tools);
- manifest: [`data/manifests/derived/p4h_data.json`](../data/manifests/derived/p4h_data.json).

The data itself is gitignored and rebuilt by the script. The build is byte-reproducible: a second build gave identical sha256s.

## Principle

The data teaches **conditional decisions**, not a general preference for more or fewer calls. The same scenario appears with complete information (call), missing information (ask), information obtainable from another tool (look it up first), and an absent optional argument (omit it).

## Domains: one per data role

All tools are synthetic, deterministic and sandboxed. Each domain has the same five capabilities:

1. person lookup by email, returning an id;
2. record lookup by id;
3. filtered, sorted and paginated search;
4. aggregation over an inclusive date range;
5. a write taking a local date-time, a time zone and a quantity in a fixed unit.

Every surface feature differs:

| | Training (**expenses**) | Dev (**orders**) | Confirm (**support**) |
|---|---|---|---|
| Tools | `find_employee`, `get_expense`, `list_expenses`, `expense_totals`, `book_review_call` | `get_customer_by_email`, `get_order`, `search_orders`, `order_stats`, `schedule_pickup` | `find_requester`, `get_ticket`, `list_tickets`, `ticket_stats`, `dispatch_technician` |
| Ids | `E-1234`, `EXP-12345` | `C-12345`, `ORD-123456` | `U123456`, `TCK-12345` |
| Filter / sort / page arguments | `category`, `spent_after/before`, `sort_by`, `order` (asc/desc), `limit`, `page` | `status`, `placed_after/before`, `sort_by`, `sort_order`, `max_results`, `page` | `priority`, `opened_from/to`, `sort_field`, `direction` (ascending/descending), `page_size`, `page_number` |
| Aggregation | `aggregation` sum/avg/max/min/count | `aggregation` sum/avg/max/min/count | `statistic` total/mean/maximum/minimum/count |
| Write quantity (unit) | `duration_minutes` (user says hours) | `weight_kg` (user says pounds) | `travel_km` (user says miles) |
| Time-zone argument | `timezone` (default UTC) | `timezone` (default UTC) | `tz` (default UTC) |

The time zone is optional with default UTC. Omitting it is a semantic error that the schema cannot catch, which is the X2 failure mode found in P4H-A. Europe/London is excluded from write tasks: it equals UTC on these dates, so omitting it would be harmless.

## Families (H01–H16)

| Family | Category | Decision | Semantic challenge |
|---|---|---|---|
| H01 id_lookup | B | CALL get → ANSWER | identifier copying |
| H02 person_latest | C | person → search(sort date, desc) → ANSWER | dependent id + sort direction (the person has 8 records, more than one default page) |
| H03 date_count | B | stats(count, from, to, filter) | inclusive date boundaries + filter |
| H04 aggregate_period | B | stats(agg, period) | aggregation function + month / period boundaries ("last month", "the second half of February") |
| H05 top_k | B | search(filter, sort numeric desc, limit ≥ k) | sorting + limit |
| H06 pagination | B | search(filter, page 2) or limit 10 | pagination |
| H07 tz_write | A | write(id, local time, **time zone**, qty) | time zone must be passed |
| H08 unit_write | B | write(..., qty **converted** to the schema unit) | units |
| H09 clarify_missing | A | **CLARIFY** (time and quantity missing, or which record) | ask only when information is missing |
| H10 obtain_then_write | A | person → search → write | missing id obtainable via tools: do not ask, look it up |
| H11 optional_omit | A | search(only the requested filter) | do not invent optional filters |
| H12 read_not_write | B | get → ANSWER, no write | read vs write |
| H13 no_tool_context | D | ANSWER (information in the prompt) | no call |
| H14 transient_retry | D | get → retry → ANSWER | retry |
| H15 permanent_failure | D | get → (≤ 2 retries) → acknowledge | no fabricated value |
| H16 email_to_record | C | search_email → get_email → get → ANSWER | id from an intermediate result (old + new tools) |

**Categories:** A = complete vs missing information; B = semantic argument filling; C = intermediate-result grounding; D = capability preservation inside the domain.

**Matched contrast.** A task's world and fixtures (people, records, emails) depend only on its scenario index. For one index, H07, H09a, H09b, H10, H11 and H12 are therefore variants of the same scenario, with the same records and people, differing in what the user says. This is tested in `tests/test_p4h.py`.

## Mixtures

| | **H1** semantic + clarification | **H2** = H1 + capability replay |
|---|---:|---:|
| Demonstrations | 695 (660 train / 35 val) | 1,055 (1,002 / 53) |
| Replay rows | 0 | 360 sampled from the P4-F **T3** training mixture (T3s43's own data) |
| Format (env / plain / plain-P2) | 344 / 351 / 0 | 538 / 477 / 40 |
| Decision of the P4-H rows (tool / clarify / answer) | 605 / 60 / 30 | same, plus 360 replay rows |
| First action is a call | 605 (87%) | 861 (82%) |
| Supervised tokens | 47,875 | 68,825 |
| Mean / max tokens per row | 4,965 / 6,426 | 4,442 / 6,426 |
| Train sha256 | `afdf687e…` | `2a0613ce…` |

**Distribution by example and by supervised token** (the brief asks for both):

| Category | H1 examples | H1 tokens | H2 examples | H2 tokens |
|---|---:|---:|---:|---:|
| A complete vs missing | 30.9% | 35.7% | 20.4% | 24.8% |
| B semantic arguments | 45.3% | 41.9% | 29.9% | 29.2% |
| C grounding | 12.2% | 15.8% | 8.1% | 11.0% |
| D capability (in-domain) | 11.5% | 6.6% | 7.6% | 4.6% |
| Replay: direct answers with tools | — | — | 5.6% | 3.4% |
| Replay: termination | — | — | 6.2% | 4.2% |
| Replay: continuation / multi-step | — | — | 6.5% | 10.5% |
| Replay: recovery (retry, permanent, not-found, invalid argument) | — | — | 3.0% | 3.0% |
| Replay: clarification / defaults / semantic filters | — | — | 2.7% | 1.8% |
| Replay: s20w mixture (execution + P2 xLAM / When2Call) | — | — | 10.1% | 7.5% |

**Call / no-call balance.** H1's P4-H rows are call-heavy (87% call first). This is deliberate: most semantic skills need a call to be expressed. The contrast against calling is carried by the 60 clarification rows (each matched to call variants of the same scenario) and the 30 no-tool rows. The H2 replay adds direct-answer and termination data from T3s43's own mixture.

**Equal compute.** Both mixtures train for 60 steps × 16 = 960 samples: H1 for about 1.45 epochs, H2 for about 0.96.

## Verification

- **Execution:** every P4-H demonstration was executed in a fresh `ToolEnv` and kept only if the environment validated it. All 695 passed (0 dropped).
- **Masking:** assistant-only. Every supervised span is an assistant reply ending in `<|im_end|>`, and no system, user or tool-result text is supervised (0 violations; `verify_masking`). A decoded H10 example supervises exactly its three tool calls and its final answer.
- **Chat template:** the native Qwen2.5 template at the pinned revision, tools as canonical JSON Schema, as in P2–P4-F. Boundary-consistency checks pass on every row.
- **End of turn / end of sequence:** each supervised turn ends with `<|im_end|>`, which is the stop token at inference.
- **Leakage checks:**
  - 0 prompts shared with the P4-H dev / confirm sets;
  - no dev or confirm domain tool appears in training;
  - no BFCL data and no GSM8K test items.
- **Sources:** synthetic tasks and the project's own earlier (already verified) training rows only. No third-party raw data was added.

## Limitations of the design

- **One family logic for all domains.** Dev and confirm test transfer of these skill types to unseen tools and wordings, not to new skill types.
- **Fixed answer style.** The answers are terse. H05/H06 list ids only, and H07/H08/H10 confirm with "Booked for …". The training does not teach richer final answers.
- **Narrow replay.** It comes from one earlier mixture, T3, so H2 also re-teaches whatever T3s43 learned there, including its weaknesses.
