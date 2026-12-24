# Paper 1 / P1-B — Routing benchmark design

**Builder:** [`paper1-tool-routing/scripts/p1b_build.py`](../paper1-tool-routing/scripts/p1b_build.py), deterministic (seed 11001). **Freeze record:** [`data/manifests/derived/paper1_bench.json`](../data/manifests/derived/paper1_bench.json) and D-066, committed before any configuration selection or confirm evaluation. The data files are gitignored and rebuilt by the script.

## Item format

```json
{"id": "...", "request": "...", "track": "seen|unseen_tool|unseen_family|hard|scale", "split": "dev|confirm",
 "candidates": [{"tool_id": "t_x7k2q", "name": "...", "description": "..."}],
 "gold": ["t_x7k2q"] | ["NO_CALL"], "label": "tool|no_call", "gold_name": "...", "k": 10,
 "provenance": {"source", "source_id", "pid", "nocall_kind", "used_in_project_sft", ...}}
```

**Shortcut prevention:**

- **Tool IDs** are fresh random strings for every item (`t_` + 5 base-36 characters). 89,261 distinct ids appear across 89,320 candidate slots in confirm, so ids carry no information.
- **Candidate order** is shuffled per item. The audit shows the gold position is uniform.

## Splits and reservation

| Mechanism | Rule |
|---|---|
| Tool groups | hash of the normalised tool **name**: 70% *seen* (allowed in training), 15% *unseen* (dev / confirm only), **15% reserved for Paper 2** (never in any Paper 1 file, never embedded) |
| Request splits | one split per entity-normalised request **skeleton**: train / dev / confirm / Paper 2 never share a template |
| Near-duplicates | eval rows with word 3-gram Jaccard ≥ 0.6 to any train-region request are dropped (955 dropped) |
| Duplicates | each request text appears at most once across all eval items (apart from the nested scale variants of one item) |
| Paper 2 reservation | 10,327 pool rows (reserved-tool rows + reserved request skeletons), stored as pids (sha `db2bedb1…`) |

## Tracks

| Track | Gold / candidates | K | dev (tool / NO_CALL) | confirm (tool / NO_CALL) |
|---|---|---:|---|---|
| **seen** | gold in the seen group; candidates = gold + original co-offered seen tools + random validated seen tools. NO_CALL: dataset-irrelevant (xLAM-irrelevance, When2Call-train, Glaive) and gold-removed | 10 | 350 / 150 | 700 / 300 |
| **unseen_tool** | gold in the unseen group; **all** candidates from the unseen group (never in training). NO_CALL: half gold-removed, half dataset-irrelevant | 10 | 350 / 150 | 700 / 300 |
| **unseen_family** | other request families: BFCL v4 (non-live and live), When2Call test, synthetic environment (P3 / P4-G / P4-H). **Original candidate sets only** | 1–37 | 392 / 208 | 952 / 548 |
| **hard** | gold + the 9 most similar **validated** registry tools (BM25 over the gold's name and description); half seen-group, half unseen-group golds | 10 | 300 / 0 | 600 / 0 |
| **scale** | one base item at K = 5, 10, 20, 50, 100, **nested** (each smaller set is a prefix of the larger one): original co-offered tools, then alternating most-similar and random validated tools | 5–100 | 70 + 30 base items × 5 | 210 + 90 base items × 5 |
| train (supervised reference only) | seen group only | 10 | 6,000 / 2,400 | — |

Confirm totals 5,600 items: 4,100 distinct requests plus the scale nesting. Dev totals 2,400.

**Composition of the unseen-family track (confirm):**

| Source | Tool items | NO_CALL items |
|---|---:|---:|
| BFCL non-live | 332 | 118 |
| BFCL live | 49 | 176 |
| When2Call test | 301 | 224 |
| Environment | 270 | 30 |

Its K is 1 for 628 items (BFCL simple / parallel, BFCL irrelevance, When2Call). Those items test call / no-call only.

## Distractor validation

A registry tool is rejected as a distractor for gold tool g when:

- its normalised name equals g's; or
- its description token-Jaccard with g's is ≥ 0.5; or
- its name-token Jaccard is ≥ 0.5 **and** its description Jaccard is ≥ 0.3.

These are likely equivalent tools that would make the label ambiguous. Random fills also exclude the request's top-50 BM25 registry tools, so a random distractor is very unlikely to be relevant to the request. Only real tools from public registries are used; none are invented.

**NO_CALL items** come in three kinds, reported separately (`nocall_kind`):

| Kind | Construction | Label confidence |
|---|---|---|
| `dataset_irrelevant` | the dataset authors' irrelevant tool sets (xLAM-irrelevance, When2Call, Glaive, BFCL irrelevance) | highest |
| `gold_removed` | an xLAM tool request with the gold tool removed; the co-offered tools from the same API remain | lower: a co-offered tool could occasionally still serve the request |
| `gold_removed_by_dataset` | When2Call test `cannot_answer` | as constructed by the dataset |
| `env_no_tool` | environment direct-answer / no-capability tasks | constructed by this project |

## Known properties and limitations

- **Lexical shortcut on the standard tracks.** With random validated distractors, the gold tool is the top BM25 match for 93–96% of seen / unseen items. The best candidate's BM25 score separates call from NO_CALL with AUC 0.91–0.94. These tracks measure routing in an easy, realistic regime where most candidates are unrelated.
  - The **hard** track (gold is the top lexical match only 66–69% of the time) and the **unseen-family** track (AUC 0.74–0.79) are the discriminating tracks.
  - Results are always reported per track.
- **No NO_CALL in the hard track.** A NO_CALL version would need similar-but-insufficient tools whose insufficiency cannot be validated automatically.
- **Paired scale curve.** The scale track interleaves similar and random distractors, so difficulty rises with K. Because the sets are nested, the accuracy-vs-K curve is paired.
- **Synthetic-environment items** keep their 15–20 original tools; their requests were written by this project.
- **Single label.** Each item has exactly one acceptable Tool ID. Equivalent tools are prevented by validation, not by multi-label gold. Residual label noise is possible, for example two differently named tools with the same function, and is not measured.
