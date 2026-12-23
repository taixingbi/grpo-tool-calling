# P3 · Task dataset audit

**Summary.**
- **Datasets:**
  - pilot: 80 tasks (8 families × 10, one family per category A–H);
  - full set: 1,074 tasks over 31 families, generated after the pilot passed all quality gates.
- **Splits are grouped by family and template, never by random rows:**
  - core families: templates t0/t1 → train, t2 → dev, t3 → in-distribution holdout;
  - 4 families appear only in an unseen-family holdout;
  - 3 families appear only in an unseen-tool holdout.
- **No leakage across splits:**
  - 0 prompts are shared across splits;
  - every template lives in exactly one split;
  - no train/dev task requires a held-out tool.
- **Provenance:** every task has its own world seed and a pinned world hash. Generation seeds and file hashes are in `data/manifests/derived/p3_tasks.json`.

## Files and provenance

| File | Tasks | Gen seed | sha256 | Bytes |
|---|---|---|---|---|
| `data/processed/p3/tasks_pilot.jsonl` | 80 | 3001 | `f929d256…` | 135 k |
| `data/processed/p3/tasks_full.jsonl` | 1,074 | 3101 | `c344d0cb…` | 1.96 M |

- **Pinned with the files:**
  - tool-definition hash `ec075105…`;
  - tzdata 2026f;
  - clock 2026-03-11T09:00 America/New_York.
- **Regeneration:** `make p3-tasks` regenerates both files bit-identically.
- **Git:** task files are regenerable artifacts (`data/processed/` is git-ignored); the manifest is tracked.

## Splits

| Split | Tasks | Families | What differs from train |
|---|---|---|---|
| train | 480 | 24 core | — (templates t0, t1; 10 tasks each) |
| dev | 192 | 24 core | held-out template t2, fresh worlds |
| `holdout_id` | 192 | 24 core | held-out template t3, fresh worlds |
| `holdout_unseen_family` | 120 | 4 | the families never appear in train/dev |
| `holdout_unseen_tool` | 90 | 3 | requires `lookup_reference_data` and/or offers `convert_timezone`, tools no train/dev task requires |

- **Templates are not mere paraphrases:** each family's four templates differ in wording and usually in structure. Examples:
  - B1 converts miles→km, lb→kg, °F→°C, and ft/in→cm (which needs arithmetic before conversion);
  - B4 varies metric, aggregation and window phrase;
  - C3 has two conditional-update templates, a metric-into-note template and an entity-through-previous-result template.
- **What `holdout_id` therefore measures:** generalization to a held-out sub-task of a seen family, a little harder than pure in-distribution.
- **Failure-recovery wrappers** (G1, G5, G6) reuse the generator of another family with the **same template index**. Their phrasing therefore stays inside the same split as the wrapped template.
  - Before this was enforced, 7 prompts crossed splits; the bug was fixed before any model run (D-034).

## Families

| Family | Category | Group | train | dev | holdout_id | unseen fam. | unseen tool |
|---|---|---|---|---|---|---|---|
| A1 service status | A single step | core | 20 | 8 | 8 | | |
| A2 incident lookup | A | core | 20 | 8 | 8 | | |
| B1 unit conversion | B semantic args | core | 20 | 8 | 8 | | |
| B2 arithmetic | B | core | 20 | 8 | 8 | | |
| B3 relative date → event | B | core | 20 | 8 | 8 | | |
| B4 metric entity resolution | B | core | 20 | 8 | 8 | | |
| B5 email filter extraction | B | core | 20 | 8 | 8 | | |
| C1 search → get | C multi-step | core | 20 | 8 | 8 | | |
| C2 retrieve → calculate | C | core | 20 | 8 | 8 | | |
| C3 retrieve → update | C | core | 20 | 8 | 8 | | |
| C4 multi-evidence (logs → KB) | C | unseen family | | | | 30 | |
| D1 notes vs KB | D disambiguation | core | 20 | 8 | 8 | | |
| D2 metrics vs logs | D | core | 20 | 8 | 8 | | |
| D3 calendar read vs write | D | unseen family | | | | 30 | |
| E1 direct answer | E no tool | core | 20 | 8 | 8 | | |
| E2 no suitable tool | E | core | 20 | 8 | 8 | | |
| F1 default parameters available | F clarification | core | 20 | 8 | 8 | | |
| F2 required info genuinely missing | F | core | 20 | 8 | 8 | | |
| F3 optional info missing | F | core | 20 | 8 | 8 | | |
| G1 transient failure → retry | G recovery | core | 20 | 8 | 8 | | |
| G2 invalid arguments → fix | G | core | 20 | 8 | 8 | | |
| G3 missing record | G | core | 20 | 8 | 8 | | |
| G4 empty search | G | unseen family | | | | 30 | |
| G5 permanent failure | G | core | 20 | 8 | 8 | | |
| G6 timeout → retry | G | core | 20 | 8 | 8 | | |
| H1 cheap vs expensive | H efficiency | core | 20 | 8 | 8 | | |
| H2 redundant-call avoidance | H | core | 20 | 8 | 8 | | |
| H3 multiple valid paths | H | unseen family | | | | 30 | |
| X1 time-zone answer | B | unseen tool | | | | | 30 |
| X2 time-zone → event | C | unseen tool | | | | | 30 |
| X3 reference-data combinations | C | unseen tool | | | | | 30 |

### Mapping to the brief's categories

| Brief category | Families |
|---|---|
| A. Single-step invocation | A1, A2 |
| B. Semantic argument construction: unit conversion / arithmetic / date-time / entity resolution / parameter extraction / defaults | B1 / B2 / B3, X1 / B4, C3-t3 / B5 / F1 |
| C. Multi-step: search→retrieve / retrieve→calculate / retrieve→update / combine evidence | C1 / C2 / C3 / C4, X3 |
| D. Similar-tool disambiguation | D1, D2, D3 |
| E. No tool needed / no suitable tool | E1 / E2 |
| F. Clarification: required info genuinely missing / optional missing / default available | F2 / F3 / F1 |
| G. Recovery: temporary failure / invalid args / missing record / empty search / recoverable timeout / permanent failure | G1 / G2 / G3 / G4 / G6 / G5 |
| H. Efficiency: multiple valid paths / redundant calls / expensive vs cheap | H3 / H2 / H1 |

- **F1 and F3 target the Phase 2 side effect:** 25 of 33 lost needed calls were unnecessary clarifications.
  - **F1 (default available):** every template has a documented default (`duration_minutes` 30; `query_logs` level and window; `query_metrics` window and aggregation; `search_email` limit). Asking instead of acting fails.
  - **F3 (optional information missing):** a missing location, attendee list or status must not trigger a question.
  - **F2 is the counterweight:** the information really is missing, and acting without asking fails.

## Composition

| Property | Full set |
|---|---|
| Tool need | required 850 · optional (computable without tools) 116 · none 108 |
| Expected decision | act with tools 966 · direct answer 36 · say no suitable tool 36 · clarify 36 |
| Multi-step (oracle ≥ 2 dependent calls) | 222 |
| Scripted failure plans | 108 (36 temporary-unavailable, 36 timeout, 36 permanent) |
| Oracle length | 0 calls: 108 · 1: 648 · 2: 266 · 3: 16 · 4: 18 · 5: 18 |
| Hidden checks per task | 2.3 on average plus the implicit ones (D-035) |
| Distinct prompts | 822 of 1,074 (some no-tool and clarification phrasings recur within a split, each with its own world) |
| Distinct worlds | 1,074 |

## Leakage and integrity checks

| Check | Result |
|---|---|
| A template appears in more than one split | 0 (unit test `test_split_grouping_and_held_out_tools`) |
| A prompt string appears in more than one split | 0 |
| Unseen-family families in train or dev | 0 |
| Train/dev tasks requiring `convert_timezone` or `lookup_reference_data` | 0 |
| Hidden spec (checks, oracle, failure plan) visible to the policy | Never. The policy receives `public_view` = `{task_id, prompt}` plus the tool definitions, then only tool observations; `public_messages_ok` is tested |
| World rebuilt at reset equals the generation-time world | Hash-checked on every reset (`world_sha256`) |
| Overlap with BFCL | None by construction: the tools, entities and phrasings are written for this environment; no BFCL item, multi-turn scenario included, is used to generate tasks |
| Real personal / enterprise data | None; all people use RFC 2606 example domains |

## External evaluation data (evaluation only, never training)

| Data | Use | Pin / hash |
|---|---|---|
| BFCL v4 multi-turn (base, miss_func, miss_param, long_context; 4 × 200) | Independent multi-turn benchmark (D-036) | gorilla `6ea5797` via the installed `bfcl_eval`; exported entries `d49429d4…` (800 rows) |
| GSM8K test, NQ-Open validation, IFEval | General-capability regression suite (D-039) | `openai/gsm8k@740312a`, `google-research-datasets/nq_open@5dd9790`, `google/IFEval@966cd89`; prompts `012165699…` |

## Limitations

- **Procedural generation, limited language:** four templates per family is little linguistic variety. A policy could learn template cues; the unseen-family and unseen-tool holdouts are the guard against that.
- **`convert_timezone` is never strictly required:** a model that knows the offsets can answer X1 without the tool. The unseen-tool split's hard requirement is therefore `lookup_reference_data` (23 of 90 tasks), plus the new combination in X2.
- **Hand-written knowledge items:** E1's direct-answer questions are a small hand-written pool (40 items in 4 disjoint sub-pools). They test "answer without tools", not knowledge breadth.
- **Free-text validation is deterministic and therefore literal:** numbers with tolerances, normalized substrings, clock-time parsing and decision-type regexes. The pilot was read by hand for false negatives and false positives (D-040). The remaining risk is unusual but correct phrasings, e.g. a correct pager code written with spaces.
