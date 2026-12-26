# Paper 1 — N9-B: controlled distractor-density dataset

**Decision:** D-092.
**Status:** built, audited, CPU only.

**Code:**
- builder [pt_n9_build.py](../paper1-post-training/data/pt_n9_build.py), seed 92001;
- relation rules [pt_n9_relations.py](../paper1-post-training/data/pt_n9_relations.py);
- audit [pt_n9_audit.py](../paper1-post-training/data/pt_n9_audit.py) → `results/PT_N9_audit.json` (**ok**);
- inputs [pt_n9_make_inputs.py](../paper1-post-training/train/pt_n9_make_inputs.py).

**Manifests:** `data/manifests/derived/pt_n9.json` and `pt_n9_inputs.json`.

**Data files:** `data/processed/pt/n9/`, gitignored.

## Definitions

- **Near-duplicate (ND) distractor:**
  - bge-m3 cosine to the gold in [0.70, 0.88); 0.70 is the N7-E density threshold and 0.88 is the N2 ceiling;
  - a different normalised name;
  - a rule-detected functional relation.
- **Excluded from NDs:**
  - `equivalent` pairs (same operation class and entity tokens, no marker difference, or near-identical descriptions): 867 pairs excluded;
  - `unclassified` pairs at cosine ≥ 0.80: 529 excluded.
- **Allowed but flagged:** `unclassified` pairs at cosine 0.70–0.80 are allowed, and the item is flagged.
- **Random filler:** cosine < 0.60 to the gold.
- **Density levels** (ND count per K):

  | K | 5 | 10 | 20 | 50 | 100 |
  |---|---:|---:|---:|---:|---:|
  | low | 0 | 0 | 0 | 0 | 0 |
  | mid | 1 | 2 | 4 | 6 | 8 |
  | high | 4 | 8 | 12 | 16 | 24 |

- **Matched triple** (dev and diag): same request, gold and K.
  - **high** = ND_high + R_base;
  - **mid** = the first `mid` of ND_high + R_base + length-matched replacements for the rest;
  - **low** = R_base + replacements.
  - The ND sets are nested, and the sets differ only in the replaced tools. Each replacement is the random filler closest in characters to the ND it replaces.
- **Loss negatives** (used only by E2's loss; every arm sees the same candidate lists):
  - up to 8 ND distractors with a functional tag, highest cosine first;
  - filled up with the highest-cosine other distractors, **never an `unclassified` ND**.
- **Ambiguity flag:** any `unclassified` ND, or any ND at cosine ≥ 0.80. The flag is reported; labels are never changed.

## Splits

| File | Rows | Requests | Labels | K | Density (tool rows) | Flagged |
|---|---:|---:|---|---|---|---:|
| `train.jsonl` | 4,000 | 4,000 | 2,287 tool / 1,713 NO_CALL | 5: 774, 10: 1,219, 20: 992, 50: 610, 100: 405 | low 572, mid 800, high 915 | 1,176 |
| `dev.jsonl` (selection) | 900 | 100 | tool | 20 / 50 / 100 × 300 | 300 / 300 / 300 | 429 |
| `diag.jsonl` (registered pilot test, **sealed until the freeze**) | 5,940 | 396 | tool | 5 / 10 / 20 / 50 / 100 × 1,188 | 1,980 each | 2,163 |

**Training NO_CALL component.**
- The 1,713 NO_CALL rows of N2 `train_hn` are copied verbatim.
- They are token-identical to S-HN's SFT rows (asserted in `pt_n9_make_inputs.py`).
- They are identical in every N9 arm.

**Training tool component.**
- **Size:** 2,287 tool rows, the same count as N2.
- **Source:** the PT training-region tool requests (`train_sft` / `train_grpo`, trainable seen gold, not held-out family).
- **Cells:** assigned to (K, density) cells with the N2 K marginal × low 0.25 / mid 0.35 / high 0.40.
- **Capacity-aware filling:** a cell is filled only by requests whose gold has enough valid NDs for that cell's exact count, so there are no downgrades (audit: every training item has exactly its specified ND count). The result has 864 distinct golds, a mean of 5.6 NDs per tool item, and 51% of E2's loss negatives are true NDs.
- **Exclusions:** one candidate request that near-duplicated a confirm2 request was excluded before selection.
- **First design, replaced before any freeze or training:**
  - The first version reused N2's own tool requests. 532 of 912 high-density items were downgraded, and only 33% of the loss negatives were NDs.
  - That would have weakened the very mechanism under test, so the design was changed.

**dev and diag requests.**
- **Independent** of every earlier request, of N9 training and of N2-confirm2: pid, exact normalised text, template skeleton, trigram Jaccard ≥ 0.5, TF-IDF ≥ 0.80.
- **Restrictions:** not from the Paper 2 reserved region; at most 4 requests per gold; xlam60k (CC BY 4.0).
- **Gold requirement:** the gold must have ≥ 24 valid NDs, so that the K = 100 high level exists.

**Availability blocker** (documented, not worked around).
- Only 496 independent requests meet these rules, against the planned 600.
  - With the original 2-per-gold cap there were 395.
  - The binding filters are "gold not a trainable seen tool" (16.3k rejections) and "fewer than 24 valid NDs" (16.1k).
- **Dev** was therefore reduced to 100 requests, and **diag** has 396 (239 distinct golds, 1.66 requests per gold).
- Gold clustering is handled by a registered sensitivity analysis (gold-clustered bootstrap).

## Quality audit (`results/PT_N9_audit.json`, ok = true)

**Integrity.**
- 1,713 NO_CALL rows identical to N2.
- 2,287 tool rows each a training-region request with its pool gold.
- Unique names in every item, exactly one gold, K = number of candidates.

**Density.**
- Every dev / diag item has exactly its specified ND count.
- No low item has any distractor at cosine ≥ 0.70.
- All 2,280 dev + diag triples are nested.
- No ND is `equivalent` when re-tagged independently.

**Context length** (rendered R_name prompt, Qwen2.5 tokenizer; low or mid vs high, same triple):

| K | median difference | p90 \|difference\| | high-density prompt tokens (mean / max) |
|---|---:|---:|---|
| 5 | −0.4% to 0% | 4.4% | 240 / 323 |
| 10 | −0.3% | 4.9% | 344 / 423 |
| 20 | −0.3% to −0.2% | 4.1% | 537 / 650 |
| 50 | −0.1% to 0% | 2.4% | 1,101 / 1,250 |
| 100 | 0% | 1.7% | 2,052 / 2,247 |

The worst median is 0.38%. Density is therefore separated from K and context length within each triple.

**Gold position:** quartile χ² (df = 3) ≤ 2.24 for every split and K (all p > 0.3).

**Contamination (counts only):** zero overlaps on all five criteria for:
- dev vs prior;
- diag vs prior;
- dev vs N9 train;
- diag vs N9 train;
- dev vs diag;
- train vs confirm2;
- dev vs confirm2;
- diag vs confirm2.

Confirm2 is read only to count overlaps (and, in the builder, to exclude by pid and text); none of its labels, candidates or predictions is used.

**Pre-existing overlap (recorded, not introduced by N9).**
- One N2 `train_hn` request (p039664) has TF-IDF 0.842 with one confirm2 request (p034485).
- N8's one-directional TF-IDF check missed it.
- The request is not in the rebuilt N9 training set (N9 tool requests were re-drawn), but S-HN was trained on it.
- `results/PT_N9_confirm2_exclusions.json` registers p034485 for exclusion as a sensitivity in any future confirm2 analysis.

## Functional relations of ND distractors (rule-based)

| Relation | train | diag |
|---|---:|---:|
| same operation, different entity | 55.1% | 59.5% |
| unclassified (flagged) | 14.5% | 9.5% |
| search vs retrieval | 10.8% | 10.2% |
| current vs historical | 9.3% | 12.7% |
| read vs write | 4.1% | 3.9% |
| different operation and entity | 3.1% | 1.9% |
| same entity, different operation | 1.4% | 0.5% |
| scope / prerequisite | 1.1% | 1.2% |
| individual vs aggregate | 0.6% | 0.5% |
| creation vs modification | < 0.1% | < 0.1% |

All eight requested distinction types are represented, but very unevenly. Creation vs modification is nearly absent: the registry's similar tools are mostly read-type APIs. Per-relation results will be descriptive only.

## Ambiguity prevalence (must be read with every result)

| Split | low | mid | high |
|---|---:|---:|---:|
| train | 0% | 53.7% | 72.0% |
| dev | 0% | 58.7% | 84.3% |
| diag | 0% | 39.3% | 69.9% |

In diag, items with at least one `unclassified` ND rise from 25% (K = 5 high) to 70% (K = 100 high), a mean of 2.2 per K = 100 high item.

**Consequences:**
- **Confounding:** ambiguity is confounded with density by construction. More NDs mean more chances of a possibly equivalent tool.
- **Effect on the density estimate:** a density effect may partly be label noise. This would bias within-triple accuracy drops upward, and it is noise shared by all arms.
- **Effect on arm differences:** label noise shared by all arms biases E2 − E1 toward zero; it does not manufacture an E2 gain.
- **Registered sensitivities:** primary contrasts are also reported on items with no `unclassified` ND and on unflagged items. The unflagged subset is small: about 14% of the primary subset.
- **No validation:** the rules are lexical heuristics with no human validation (no annotation, by instruction).
