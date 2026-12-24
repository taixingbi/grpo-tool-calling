# Paper 1 / P1-A — Dataset audit for tool routing

**Script:** [`paper1-tool-routing/scripts/p1a_convert_audit.py`](../paper1-tool-routing/scripts/p1a_convert_audit.py). **Output:** [`results/P1A_dataset_audit.json`](../results/P1A_dataset_audit.json) (aggregates only).

The converted pool (`data/processed/paper1/pool.jsonl`) and the tool registry are gitignored. No third-party content is published; the script regenerates them from the pinned raw data.

## Standard routing record

Every source row becomes:
- the request;
- the offered tools (name and description);
- the gold tool name or `NO_CALL`;
- provenance (source, source id);
- a category;
- a flag for whether the row was in one of this project's earlier SFT mixtures.

Only two categories carry a routing label:

| Category | Meaning | Routing label |
|---|---|---|
| `single_tool` | exactly one distinct gold tool among the offered tools | that tool |
| `no_call` | tools offered, none should be called (irrelevant / unsupported / gold removed by the dataset) | `NO_CALL` |
| `excl_multi_tool` | gold uses ≥ 2 distinct tools | excluded (not one decision) |
| `excl_clarification` | the right reply asks the user for missing information | excluded (not a routing label under the D-065 boundary) |
| `excl_ambiguous` | no ground truth, or reference paths disagree on the first tool | excluded |
| `excl_contaminated` | xLAM rows removed in Phase 2 for BFCL overlap | excluded |
| `excl_duplicate_of_when2call` | BFCL-live question also in the When2Call test set | excluded (kept once, via When2Call) |
| `excl_no_tools` | no tools offered | excluded |

A parallel call of one tool (several calls of the same function) is a single routing decision and is kept as `single_tool`.

## Sources

| Source | License (declared) | Rows | Usable routing | of which NO_CALL | Distinct offered tools | Distinct gold tools | Candidates / item (min / median / max) | Descriptions | In earlier project SFT |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| xLAM-60k (P2-processed) | CC-BY-4.0, gated | 55,234 | 36,614 | 0 | 4,189 | 2,823 | 1 / 2 / 8 | 100% | 54,815 |
| xLAM-irrelevance-7.5k | CC-BY-4.0 | 5,036 | 4,007 | 4,007 | 3,172 | — | 1 / 2 / 7 | 100% | 0 |
| When2Call train | CC-BY-4.0 | 13,298 | 4,594 | 4,594 | 3,671 | — | 1 / 2 / 7 | 100% | 4,000 |
| When2Call test (MCQ) | CC-BY-4.0 | 3,652 | 2,332 | 1,037 | 1,082 | 269 | 1 / 3 / 37 | 100% | 0 |
| Glaive v2 (no-tool subset, P2) | Apache-2.0 | 6,019 | 1,620 | 1,620 | 2,251 | — | 1 / 1 / 1 | 100% | 0 |
| BFCL v4 non-live (simple, multiple, parallel, parallel-multiple, irrelevance) | Apache-2.0 | 1,240 | 1,049 | 240 | 1,770 | 758 | 1 / 1 / 4 | 100% | 0 |
| BFCL v4 live (simple, multiple, parallel, parallel-multiple, irrelevance, relevance) | Apache-2.0 | 2,251 | 1,111 | 853 | 2,095 | 304 | 0 / 1 / 37 | 100% | 0 |
| Synthetic environment (P3, P4-G, P4-H tasks; first decision) | project code | 2,002 | 1,670 | 180 | 34 | 31 | 15 / 15–20 / 20 | 100% | 480 (P3 train / pilot) |

**Exclusions:**

| Source | Exclusions |
|---|---|
| xLAM | 18,620 multi-tool; 4,766 contaminated |
| When2Call train | 6,765 clarification; 1,939 without tools |
| When2Call test | 1,062 `request_for_info` (clarification); 258 without tools |
| Glaive | 4,399 clarification |
| BFCL | 207 multi-tool; 16 live-relevance without ground truth; 1,108 live items duplicated in When2Call test |
| Environment | 268 ambiguous first decision (alternative paths start differently, or a no-call path is also valid); 104 clarification |

**Registry** (distractor pool, public training-side sources only: xLAM, xLAM-irrelevance, When2Call train, Glaive): 6,444 distinct (name, description) tools under 4,213 distinct normalised names. The same name with several descriptions is common, for example generic `search` endpoints of different APIs.

## Observations

1. **Coverage is complementary.** No single public dataset covers both halves of routing:
   - xLAM has 36.6k single-tool examples but no NO_CALL;
   - When2Call, xLAM-irrelevance and Glaive supply about 10k NO_CALL examples;
   - When2Call test and BFCL are the only sources with both labels from one family.
2. **Candidate sets in the sources are tiny** (median 1–3). Raw source sets mostly test whether to call, not which tool. The benchmark therefore builds controlled candidate sets (K = 5–100) from the registry ([P1B_benchmark_design.md](P1B_benchmark_design.md)).
3. **Multi-tool and clarification cases are large.** 34% of xLAM rows are multi-tool; 51% of When2Call train and 29% of When2Call test are clarification. Under the strict router boundary they are not routing decisions and are excluded, not silently relabelled.
4. **Same name, different tool.** In 7 xLAM rows two offered tools share the gold's name. These rows are dropped from candidate construction by name deduplication.
5. **Contamination.**
   - xLAM rows that overlap BFCL were already removed in Phase 2.
   - When2Call test is derived from BFCL v2 Live; its NO_CALL items remove the gold tool. The two are therefore treated as one family, and the duplicates are kept once.
   - Nearly every xLAM row (54,815) and 4,000 When2Call-train rows were in an SFT mixture of this project (E2, s20w and descendants). Those checkpoints are historical references only on xLAM-derived tracks.
   - The frozen base and 7B models were not trained on these data by this project; their pre-training exposure is unknown.
6. **License.** All public sources are CC-BY-4.0 or Apache-2.0: redistribution is allowed with attribution. Under the project rule they are **not** redistributed; only scripts, manifests (sha256) and aggregate counts are published.
   - xLAM is gated: access requires accepting its terms.
   - BFCL is an evaluation benchmark and is never used for training. Here it appears only in evaluation tracks.
   - Licenses are declared, not legally reviewed.
