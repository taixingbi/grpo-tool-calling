# Phase 4-H — P4H-C: evaluation independence audit

**Run:** before any P4-H training. **Script:** [`scripts/p4h_audit.py`](../scripts/p4h_audit.py). **Output:** [`results/P4H_independence_audit.json`](../results/P4H_independence_audit.json) (aggregate counts only, no prompt text). The measures reuse the P4-G audit code.

## Frozen evaluation sets

| Set | Domain | n | sha256 | Generation seed | Role |
|---|---|---:|---|---:|---|
| P4-H dev | orders | 192 (16 families × 2 templates × 6) | `8c2a3510…` | 9401 | diagnostic only (D-063); no selection is made on it |
| P4-H confirm | support | 256 (16 × 2 × 8) | `527fd75b…` | 9501 | primary comparison; frozen in D-063 before training |

**Gates** ([`scripts/p4h_build_eval.py`](../scripts/p4h_build_eval.py)): every task's oracle and every alternative succeed; every known-incorrect trajectory and the empty answer fail; no hidden value appears in the prompt; the oracle satisfies the task's semantic spec. **All pass on both sets.**

**Decision mix of each set:** 13 tool families, 1 clarification family (H09, both "missing time / quantity" and "which record"), 1 no-tool family (H13, 8 or 16 tasks), and retry / permanent-failure families. The set contains:

- missing-information and clarification cases (H09);
- semantic-argument challenges (H02–H08, H10–H12);
- multi-step dependencies (H02, H10, H14, H16);
- no-tool tasks (H13).

## 1. Text overlap with every historical corpus

Counts of P4-H prompts with a match. "Skeleton" means the same template once entities, numbers, dates and names are normalised. "Near-duplicate" means a word 3-gram Jaccard ≥ 0.6.

| Compared with | n | P4-H dev: exact / skeleton / near-dup | P4-H confirm: exact / skeleton / near-dup |
|---|---:|---|---|
| P2 SFT xLAM train | 54,834 | 0 / 0 / 0 | 0 / 0 / 0 |
| P2 SFT When2Call train | 13,098 | 0 / 0 / 0 | 0 / 0 / 0 |
| P2 SFT Glaive no-tool train | 5,819 | 0 / 0 / 0 | 0 / 0 / 0 |
| BFCL single-turn prompts | 3,475 | 0 / 0 / 0 | 0 / 0 / 0 |
| P3 train / dev / holdouts | 480 / 192 / 402 | 0 / 0 / 0 | 0 / 0 / 0 |
| P4 execution-SFT train | 200 | 0 / 0 / 0 | 0 / 0 / 0 |
| P4-E mix20w train / P4-E confirm | 950 / 402 | 0 / 0 / 0 | 0 / 0 / 0 |
| P4-F T3 train / P4-F confirm / P4-F GSM-T | 1,032 / 402 / 350 | 0 / 0 / 0 | 0 / 0 / 0 |
| P4-G dev / P4-G confirm | 192 / 288 | 0 / 0 / 0 | 0 / 0 / 0 |
| **P4-H H1 / H2 training rows** | 660 / 1,002 | 0 / 0 / 0 | 0 / 0 / 0 |
| **P4-H dev → confirm** | 192 → 256 | — | 0 / 0 / 0 (median max-Jaccard 0.04, p95 0.12) |

The highest p95 max-Jaccard of P4-H confirm against any corpus is 0.16 (against the P4-H training rows); P4-H dev reaches 0.375 against P4-G dev. Both are far below the 0.6 near-duplicate threshold.

**The P4-G confirm set is not reused as confirmation.** It was evaluated in Phase 4-G and appears in P4-H only as a regression check.

## 2. Tool and argument-schema overlap

| | Dev (orders) | Confirm (support) |
|---|---|---|
| Domain tools never supervised in any training corpus | `get_customer_by_email`, `search_orders`, `order_stats`, `schedule_pickup` | **all five**: `find_requester`, `get_ticket`, `list_tickets`, `ticket_stats`, `dispatch_technician` |
| Domain tool names that occur in some earlier training data | `get_order`: the name occurs in xLAM-derived replay rows (P4-E mix), with a different schema | none |
| Argument names shared with the training domain | `sort_by`, `page`, `aggregation`, `timezone` (and the same aggregation enum values) | **none** |
| Argument names shared between dev and confirm | — | none |
| Old tools used in combination | `search_email`, `get_email` (H16; seen in training) | same |

So the confirm set is the more distant test: different tool names, argument names, enum vocabularies (for example `ascending`/`descending`, `total`/`mean`/`maximum`), id formats and unit. Dev shares some argument vocabulary with training.

## 3. World-fixture overlap

| | train ∩ dev | train ∩ confirm | dev ∩ confirm |
|---|---:|---:|---:|
| Record / person identifiers | 0 | 0 | 0 |
| Email addresses | 0 | 0 | 0 |

Fixtures are generated per scenario index from each split's own seed: 6 worlds in dev and 8 in confirm, each with 8 people and 40 records. Person names come from one shared pool of 400 first × last combinations; the email domains differ, so the addresses do not collide. The base synthetic world (user, contacts, mailbox, services) and the 15 original tools are the same in every task. This is inherited from P3.

## 4. Shared generation patterns that text measures cannot see

1. **One family logic** (H01–H16) generates the training, dev and confirm tasks. The same decision structures appear in all three domains, so dev and confirm test **transfer of the trained skill types** to unseen tools, argument names, units, wordings and fixtures. They do not test unseen skill types.
2. **Capability shape.** The three domains share one shape: person by email, get by id, search with filters / sort / page, aggregate over a date range, and a write with local time, time zone and quantity.
3. **Same author, same environment code, same generic validator check types** as every earlier phase. The P4-H write check (`p4h_write`) and the semantic-argument metric (`src/evaluation/p4h_semantic.py`) are new code, independent of the success validator.
4. **Same fixed clock** (2026-03-11) and the same 13-zone time-zone list as earlier phases.

## Verdict

| | P4-H dev | P4-H confirm |
|---|---|---|
| Prompt text, templates, near-duplicates | independent of every earlier corpus and of P4-H training | independent of every earlier corpus, of P4-H training and of P4-H dev |
| Tools / argument schemas | 4 of 5 tools never trained; 4 argument names shared with training | no tool, argument name or enum vocabulary shared with training |
| Fixtures | independent | independent |
| Task logic | shared with training | shared with training |
| Environment | same | same |

**Claim allowed:** generalization of the trained skill types to unseen tools, schemas, units and wordings within the same synthetic environment.

**Not allowed:** cross-environment generalization, generalization to unseen skill types, or real-API behaviour.

The confirm set is treated as confirmatory for that claim. Because of the shared task logic and author, it is weaker evidence than a set written independently by someone else.
