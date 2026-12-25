# P1-E0 — Evaluation independence (fresh development and confirmation sets)

**Decision records:** D-069 (sets and the sealed-collection procedure, before any P1-E method was run) and D-070 (protocol freeze before unsealing).

**Code:**
- [`p1e_build.py`](../paper1-tool-routing/scripts/p1e_build.py)
- [`p1e_xdomain.py`](../paper1-tool-routing/scripts/p1e_xdomain.py)
- [`p1e_items.py`](../paper1-tool-routing/scripts/p1e_items.py)

**Freeze record:** [`data/manifests/derived/paper1e_bench.json`](../data/manifests/derived/paper1e_bench.json)

## 1. Why new sets

The P1-B confirmation set was inspected during P1-C and P1-D: per-track results were read, and the supervised reference was redesigned after its confirm score had been seen.
- **Its role now:** it is kept unchanged as a **historical benchmark and regression set**.
- **No P1-E selection uses it.** All P1-E selections are made on a new development set and tested once on a new, sealed confirmation set.

## 2. Construction and eligibility

A pool row is eligible only if every condition below holds.

| Condition | Rows removed |
|---|---:|
| Its request skeleton lies in the P1-B *evaluation* region (never the training or Paper 2 region) | 25,280 (train region) + 724 (train-template exclusions) |
| It is not one of the 10,327 Paper 2 reserved rows, and no candidate belongs to the Paper 2 tool group | 620 family rows with a reserved-group tool |
| It was not used by any P1-B item (pid or normalised text) | 8,434 |
| Its skeleton occurs in no P1-B item (train, dev or confirm) | 1,067 |
| It is not a near duplicate (word-trigram Jaccard ≥ 0.6) of any P1-B request | 748 |

Eligible rows after filtering:

| Kind | Dev region | Confirm region |
|---|---:|---:|
| Seen-group tool requests | 1,235 | 2,446 |
| Unseen-group tool requests | 370 | 710 |
| NO_CALL (dataset-labelled) | 342 | 689 |
| Eval-only families | 463 | 910 |

**Fresh split:** by a *new* skeleton hash (salt `p1e_split`): 34% dev, 66% confirm. A request template therefore belongs to exactly one split.

## 3. Frozen sets

| Set | Items | sha256 (prefix) | NO_CALL | Multi-gold |
|---|---:|---|---:|---:|
| P1-E dev | 1,437 | `285af5a0` | 563 | 35 |
| P1-E confirm | 2,908 | `7f157a73` | 1,141 | 77 |
| Cross-domain dev (calendar, inventory) | 100 | `9d4d8a7c` | 20 | 0 |
| Cross-domain confirm (cloud monitoring, document retrieval, customer support, data analytics) | 200 | `9a2daf90` | 40 | 0 |

**Tracks** (dev / confirm items):

| Track | Role | Dev | Confirm | Construction |
|---|---|---:|---:|---|
| std | core | 300 | 600 | gold (seen or unseen tool group) + original offered tools + random fills, K = 10 |
| nc_irrelevant | core | 100 | 200 | dataset-labelled irrelevance (xLAM-irrelevance, When2Call, Glaive) |
| nc_removed | core | 49 | 100 | gold removed; remaining candidates checked for potential satisfiers (§4) |
| similar | core | 100 | 200 | gold + 9 most similar validated, non-satisfying registry tools |
| lex_low | core | 80 | 160 | requests sharing ≤ 1 content token with the gold's name + description |
| family | core | 102 | 231 | BFCL v4 / When2Call-test requests with their original candidate sets |
| nc_near_miss | provisional | 57 | 117 | gold removed and replaced by its nearest non-satisfying neighbours |
| lex_trap | provisional | 100 | 200 | gold + the registry tools lexically closest to the request (see §5) |
| equiv | provisional | 35 | 77 | gold + one functionally equivalent tool (both accepted) + 8 similar tools |
| ambiguous | separate | 14 | 23 | gold-removed items that failed the satisfier check |
| scale | registry size | 500 (100 bases) | 1,000 (200 bases) | nested K = 5 / 10 / 20 / 50 / 100 |
| cross-domain | E5 | 100 | 200 | authored synthetic domains (§6) |

- **Primary composite:** the six core tracks (dev 731 items, confirm 1,491; an earlier draft said 1,391, an arithmetic error).
- **Excluded from the primary metric:** provisional tracks, `ambiguous`, scale and cross-domain are reported separately.

**Sources** (confirm):

| Source | Rows |
|---|---:|
| xLAM-60k | 2,177 |
| xLAM-irrelevance | 266 |
| When2Call train | 231 |
| When2Call test | 105 |
| BFCL v4 | 126 |
| Glaive | 3 |

The project's synthetic environment does **not** appear in the fresh family track. Every environment row offers at least one tool whose name falls in the Paper 2 group, so all were excluded (§7).

## 4. Independence checks (asserted by the builder and `tests/test_p1e.py`)

| Check | Result |
|---|---:|
| Skeletons shared between P1-E dev and confirm | 0 |
| Skeletons shared with any P1-B split | 0 |
| Pool rows (pids) shared with P1-B | 0 |
| Near duplicates (Jaccard ≥ 0.6) of P1-B requests | 0 (748 removed) |
| Paper 2 reserved rows used | 0 |
| Candidates from the Paper 2 tool group | 0 |
| Duplicate Tool IDs within an item | 0 |

**Shortcut controls:** fresh random Tool IDs (`t_` + 5 base-36 characters) and a shuffled candidate order for every item, as in P1-B.

## 5. The lexical shortcut: addressed only partly

The share of tool items whose gold is BM25's top-1 candidate is a data property. It was measured on **dev only**, before any analysis.

| Set | Gold = BM25 top-1, dev | Confirm (computed after unsealing) |
|---|---:|---:|
| P1-B seen / unseen tool (for reference) | 96.0 / 92.3% | — |
| P1-B hard / unseen family | 74.7 / 74.5% | — |
| P1-E std | 91.7% | 94.3% |
| P1-E similar | 97.0% | 94.5% |
| P1-E lex_trap | 98.0% | 95.0% |
| P1-E family | 91.5% | 90.8% |
| P1-E lex_low | 77.5% | 74.4% |
| P1-E scale (K = 5 … 100) | 94–99% | 96–99% |
| **Cross-domain (synthetic)** | **50.0%** | **55.0%** |

1. **The label-safety rule and lexical traps conflict.**
   - **The rule:** to avoid false labels, `could_satisfy` rejects any distractor whose lexical match to the request is ≥ 0.8 × the gold's.
   - **The conflict:** that rule removes precisely the lexically competitive distractors that `lex_trap` was meant to contain.
   - **Result:** `lex_trap` therefore has almost no lexical traps (98% BM25-solvable). The fresh `similar` track is *easier* lexically than the P1-B `hard` track (97% vs 75%). The safety rule removed the competitive distractors there too.
   - **When found:** this was discovered on dev before any method analysis.
   - **What was kept:** the sets are kept as frozen, and the provisional tracks are interpreted accordingly (D-070).
2. **Real lexical difficulty is limited to:**
   - the cross-domain set (BM25 top-1 50%);
   - `lex_low` (77.5%);
   - the BM25 failures inside the core composite.
3. **D-070 pre-registers a *lexically-hard stratum*:** core tool items whose gold is not BM25's top-1, plus NO_CALL items whose top BM25 score passes the dev-fitted BM25 threshold.
   - **Purpose:** this stratum is defined by BM25's own errors. It is used only to compare LLM methods and hybrids with each other (where does an LLM add value beyond lexical match). It never serves as evidence against BM25.

**Bottom line:** the fresh benchmark is independent, but it does **not** remove the lexical shortcut. The strongest evidence about semantic routing comes from the cross-domain set and `lex_low`, and both are small.

## 6. Cross-domain set (P1-E5)

- **Content:** six operational domains (cloud monitoring, calendar and scheduling, document retrieval, inventory, customer support, data analytics). Each has 8 tools, including deliberate near-duplicates (CPU vs memory metrics; acknowledge vs silence alerts; search vs similar documents; create vs reschedule events).
- **Authorship:** all tools and requests were written for this project by one author (Claude). They contain no third-party or enterprise text.
- **Per tool:** 5 requests, 2 lexical and 3 paraphrased.
- **Per domain:** 10 NO_CALL requests: in-domain operations that no listed tool performs, plus two general requests. Each was checked against all 8 domain tools.
- **Candidates:** 8 domain tools + 2 random registry tools, K = 10.
- **Split by domain:** calendar and inventory are used only as dev sanity checks (no threshold is fitted on any cross-domain item). The other four domains are confirm.
- **Novelty:** 42 of the 48 tools have neither their normalised name nor a description with token-Jaccard ≥ 0.3 anywhere in the public registry. The six exceptions are create_alert_rule, create_event, list_events, reschedule_event, get_timezone_offset and get_document.

## 7. Correction to P1-B (found while building P1-E0)

**What was wrong:**
- **The leak:** P1-B's unseen-family track used original candidate sets that contain tool names from the Paper 2 tool group: 278 dev and 664 confirm items, 53 / 120 of them with such a gold tool. P1-B claimed that never happened.
- **The P1-B results stand:** they are valid routing measurements and are not changed.

**What follows:**
- **Paper 2:** the reservation must treat BFCL, When2Call-test and environment tool names that occur in P1-B items as exposed. The 10,327 reserved pool rows themselves were never used.
- **Fresh sets:** they exclude every row with a reserved-group tool (D-069).

## 8. Collection and sealing

- **One window:** all LLM and CPU outputs for dev and confirm were collected in one GPU window, to keep shared-service downtime short.
- **Sealing:** confirm outputs were written to `sealed/` directories, with their sha256 recorded when they were collected.
- **The guard:** [`p1e_analyze.py`](../paper1-tool-routing/scripts/p1e_analyze.py) reads only dev until `results/P1E_protocol_freeze.json` exists. It refuses any sealed file whose hash changed, and it re-derives the dev-fitted selections to check that they equal the frozen ones.
- **What this means:** confirm *inference* happened before the freeze, but confirm *analysis* happened only after it.

## 9. Remaining independence limits

- **Pretraining exposure is unknown.** The frozen Qwen2.5 models may have seen xLAM, BFCL or When2Call text during pretraining; this cannot be measured. It affects every LLM method alike, but not the CPU baselines.
- **xLAM dominates.** xLAM-derived rows are 75% of P1-E confirm, so the "public tool universe" is narrow.
- **Family is a public benchmark.** The family track is BFCL / When2Call only. The project environment could not be used without touching the Paper 2 reservation.
- **No human labels.** See [P1E_label_quality_audit.md](P1E_label_quality_audit.md).
