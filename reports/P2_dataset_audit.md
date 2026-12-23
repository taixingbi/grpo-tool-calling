# P2 · Dataset audit: cleaned xLAM and no-tool sources

**Scope.** This audit builds the Phase 2 SFT training pools. It covers:
- xLAM: cleaning, quarantine and decontamination.
- Three no-tool candidates: filtered Glaive v2, xlam-irrelevance-7.5k and When2Call.
- Contamination checks against BFCL.
- An untouched confirmatory benchmark, reserved for later.

**Code and outputs.** `scripts/p2_build_data.py` produces:
- `data/manifests/derived/p2_sft_data.json`: counts, rules and sha256 hashes.
- `results/P2_dataset_audit_stats.json`.
- `results/P2_manual_review_sample.jsonl`: the seeded manual-review sample.

The pools are written to `data/processed/p2/` (gitignored, regenerable). Each pool has train, val and removed files. Every excluded record is kept in its `removed` file with all of its reasons. Raw records are never edited, and pools refer back to them by original id or index.

## 1. Availability, licences, revisions, provenance

| Source | Revision | Licence | Records | Provenance |
|---|---|---|---|---|
| Salesforce/xlam-function-calling-60k | `26d14eb` (gated, access granted) | CC-BY-4.0 | 60,000 | Synthetic (APIGen), RapidAPI-style tools |
| MadeAgents/xlam-irrelevance-7.5k | `34323bf` | CC-BY-4.0 | 7,500 | Derived from xLAM-60k (Hammer). 7,500 of 7,500 queries match an xLAM query, with the gold tool removed |
| nvidia/When2Call `train_sft` | `0582f77` | CC-BY-4.0 | 15,000 | Synthetic. All 34,287 offered tool names occur in xLAM, and 7,888 queries are verbatim xLAM queries |
| nvidia/When2Call test (MCQ / LLM-judge) | `0582f77` | CC-BY-4.0 | 3,652 / 300 | **Derived from BFCL v2 live_simple / live_multiple.** Not independent of our benchmark; not used |
| glaiveai/glaive-function-calling-v2 | `e7f4b64` | Apache-2.0 | 112,960 conversations | Synthetic (audited in P0) |

All files are hashed in `data/manifests/{xlam_irrelevance,when2call}.json`.

**Source formats that differ from their cards or from expectation:**
- **xlam-irrelevance has no assistant text.** Every `answers` is `"[]"`. A target reply must be supplied, and anything we supply is synthetic.
- **When2Call `train_sft` contains only text replies**, no tool calls. It holds two kinds of reply, "cannot answer" and "request for info", but the source does not label which is which, so we classify them (§3).
- **When2Call tools put `required` at the tool's top level**, not inside `parameters`. That holds for 31,617 of 34,287 tools; the rest have no `required` list. Parameter types use xLAM's Python type strings. Our adapter converts the types with the xLAM converter and **keeps the source's explicit `required` list as the label**.

## 2. xLAM cleaning

| Step | Rule | Samples (any reason) | Primary reason |
|---|---|---|---|
| Confirmed incorrect labels | Python code expression where a literal is expected (`'math.pi / 2'` for a float, `"datetime.today().strftime(...)"` for a date, `'[0.015] * 12'` for a list). Parameters that are meant to take code (`function`, `expression`, `code`, …) are exempt | 212 | 212 |
| Quarantine: schema-invalid | The gold call fails our validator: wrong type (mostly float for `int`), `None` values, missing required argument, unknown argument, duplicate tool names. **No corrections applied** | 2,127 | 1,921 |
| BFCL contamination | Exact normalized query, template key, or an offered tool whose schema (name + parameter-name set) occurs anywhere in our BFCL data. "Our BFCL data" means the P1 splits plus live_relevance and the confirmatory Java/JavaScript sets | 2,597 | 2,300 |
| Exact duplicates | Same messages, tools and calls | 333 | 333 |
| **Kept** | | **55,234** | train 54,834 / val 400 |

**Why quarantine instead of correcting.** One deterministic fix would be justified: retyping `int` to `number` when the gold value is a float (about 2,066 calls, e.g. latitudes). But it would change the tool schema the model is shown, and the remaining 54,834 samples are plenty. We record the option and do not apply it (D-022).

**Label-error count.** The P0 count of 13 expression errors came from a narrower pattern. Of these 212, 206 are also schema-invalid; only 6 would have passed validation.

**What remains.** The kept pool has 29,087 parallel and 25,747 single-call samples. 20.0% of kept samples share a coarse tool family with BFCL. That is a domain overlap, not leakage (see P0 §3). It is recorded per sample as `metadata.bfcl_family_overlap`, so results can later be split on it.

## 3. No-tool decision taxonomy

Every sample gets a `decision_type`:

| Type | Meaning | Correct behaviour |
|---|---|---|
| `tool_call_required` | A suitable tool exists and the request supplies the information it needs | Call it |
| `no_suitable_tool` | The request needs a capability or data that no offered tool provides | Say so; do not call |
| `clarification` | A suitable tool exists but required information is missing | Ask for it |
| `direct_answer` | Answerable without tools (knowledge, arithmetic, list or string manipulation) | Answer |
| `no_tool_necessary` | Conversational (greeting, thanks) | Reply |
| `safety_refusal` | Harmful request | Refuse |

Text targets are classified with documented regexes (clarifying question, statement of inability, computable task), and then checked by manual review.

**Safety.** The harm-keyword detector fired on 21 kept requests. On review, **none was harmful**: Counter-Strike "weapon" skins, phishing-URL *checks*, *To Kill a Mockingbird*. So **no source contains real safety-refusal data**. The keyword is kept only as a review flag (`metadata.harm_keyword`).

**Gap.** None of the three sources provides faithful `direct_answer` or `no_tool_necessary` targets:
- Glaive's "direct answers" are mostly noise (P0).
- xlam-irrelevance has no text at all.
- When2Call refuses even tasks the model could do itself.

Our pools therefore teach "no suitable tool" and "clarification" only.

### Per-source results

| | When2Call | xlam-irrelevance | Glaive v2 (no-tool) |
|---|---|---|---|
| Converted | 15,000 | 7,500 | 40,595 |
| Types before filtering | 7,533 no-suitable / 7,461 clarification / 6 direct | 5,075 no-suitable / 2,425 direct-answer (removed tool was a pure computation, or the query is computable) | 14,969 / 17,631 / 7,994 / 1 |
| Refusal of a computable task (a direct answer is appropriate), removed | 886 | (included in the 2,425 direct-answer removals) | 3,627 |
| Label conflict with xLAM, removed: same query, and xLAM's gold tool(s) are offered, so xLAM says call | **373** (346 are clarifications of complete xLAM queries) | 2 | 0 |
| Equivalent of the removed gold tool still offered (same family + parameter set), removed | n/a | 3 | n/a |
| Announces a call without making one ("Let me calculate…"), removed | 0 | 0 | 4,634 |
| Schema-invalid tool definitions, quarantined | 47 | 20 | 79 |
| BFCL contamination (exact / template / tool schema), removed | 1 / 3 / 233 | 6 / 11 / 259 | 1 / 0 / 3,931 |
| Duplicates (query + tool names) | 248 | 13 | 20,799 |
| **Kept (train / val)** | **13,098 / 200** | **4,836 / 200** | **5,819 / 200** |
| Kept composition | 6,438 no-suitable + 6,660 clarification (train) | 4,836 no-suitable | 1,564 no-suitable + 4,255 clarification |
| Offered zero tools | 1,909 | 1,029 | 0 |
| Target text | Natural, source-provided | **Synthetic: 8 fixed templates**, seeded choice | Natural, extremely templated (pizza or flight requests) |

### Manual label review

I (Claude) read every row of two seeded review samples. Each verdict is my own judgement.

| Pool / type | Before computable-task filter | After filter (fresh sample) |
|---|---|---|
| When2Call no-suitable-tool | ~11/15 correct. 3–4 refused computable tasks ("reverse the sentence", "pick the top 6 numbers", "next greater element") | **19/20** ("Generate 1 Lorem Ipsum paragraph" should be answered directly) |
| When2Call clarification | 14/15 (one asks for x-values the query already gives) | ~19/20 |
| xlam-irrelevance | ~10/15 (Armstrong number, Fibonacci, "What does Islam say about family" are direct-answer items) | ~19/20 |
| Glaive no-suitable-tool / clarification | 15/15 and ~14/15, but near-duplicate templates | not re-sampled (pool unchanged in kind) |

The review found two filter defects, both now fixed:
1. The first "data tool" regex treated "Checks if…" tools as data access.
2. The first computable-task regex missed list literals and string operations.

**Estimated residual label noise** after filtering: about 5% in each pool. With 20 items per stratum, that estimate is rough (±10 pp).

## 4. Contamination: no-tool pools vs BFCL

Removal used the same three rules as for xLAM (exact query, template, tool schema), against all BFCL single-turn data we hold.

**xlam-irrelevance needs particular care.** Its queries are xLAM queries, and its tool lists are xLAM tool lists with the gold tool removed. So it inherits xLAM's contamination: 259 tool-schema hits. All were removed along with xLAM's own. It adds no BFCL queries of its own beyond 6 exact and 11 template matches, also removed.

**When2Call train vs BFCL** has 1 exact, 3 template and 233 tool-schema hits, all removed.

**The When2Call test set *is* BFCL** (live_simple / live_multiple items with modified tools). We do not use it, neither for training nor as an "independent" benchmark.

## 5. Choice of initial no-tool source (D-023)

**When2Call is the initial no-tool source** for the E2–E4 ratio ablation:
- It is the only source with natural target text for both relevant types, no-suitable-tool and clarification.
- Its tools come from the same distribution as xLAM.
- It has a published construction method (NAACL 2025).
- It had the highest precision after filtering.

**The no-tool rows keep the pool's natural mix**: 49% no-suitable-tool, 51% clarification.

**Risk.** BFCL has no clarification items, so clarification data can only lower measured BFCL accuracy, by turning calls into questions. This is tracked in the transition analysis (missing calls).

**Alternatives held in reserve**, both audited above:
- xlam-irrelevance: synthetic templated text.
- Filtered Glaive: templated, independent of xLAM.

## 6. Untouched confirmatory benchmark (D-024)

The P1 holdout results have already been observed. To preserve a benchmark that no Phase 2 decision has seen, we downloaded and froze by hash (`data/manifests/bfcl_v4_confirm.json`):
- BFCL v4 `simple_java` (100) and `simple_javascript` (50), from the same gorilla commit.
- BFCL v4 `live_relevance` (16), already held.

They have never been scored, and their queries and tools were only used to decontaminate training data.

**Limitations:**
- 166 samples.
- Language-specific typing (Java/JS). It is a confirmatory check of generalisation, not a replacement for the holdout.

## 7. Final pool hashes (train files, canonical JSONL)

| Pool | Rows | sha256 (prefix) |
|---|---|---|
| xlam.train | 54,834 | `73910fd349d3b842` |
| when2call.train | 13,098 | `526e8b2570eddc52` |
| xlam_irrelevance.train | 4,836 | `d1d2ecfcda834963` |
| glaive_notool.train | 5,819 | `f117391b3abad095` |

Full hashes for these files and the val/removed files are in `data/manifests/derived/p2_sft_data.json`. The tokenized mixtures and their hashes are in `data/manifests/derived/p2_mix_*.json`.
