# P1-E0 — Label quality and the human-audit packet

**Status:** no human annotation has been performed. Findings that depend on NO_CALL labels, similar-tool labels or functional-equivalence labels are therefore **provisional**. Nothing here is a fabricated or simulated human judgement.

## 1. Automatic label rules (applied before freezing; [`p1e_build.py`](../paper1-tool-routing/scripts/p1e_build.py))

**Potential satisfier (`could_satisfy`).** A non-gold candidate *c* is treated as possibly able to serve the gold tool *g*'s request if any of these holds:

| Rule | Criterion |
|---|---|
| P1-B equivalence | same normalised name; description Jaccard ≥ 0.5; or name Jaccard ≥ 0.5 with description Jaccard ≥ 0.3 |
| Description similarity | token-Jaccard with *g*'s description ≥ 0.25 |
| Name similarity | name-token Jaccard ≥ 0.34 |
| Request match | lexical match to the request ≥ 0.8 × *g*'s match |

The rules are used in three ways:

| Use | Effect | Count |
|---|---|---:|
| **Distractors** (all tracks) | a potential satisfier is never used as a plain distractor; it is dropped and replaced | 115 dropped |
| **Gold-removed NO_CALL** (`nc_removed`, `nc_near_miss`) | the label is kept only if no remaining candidate is a potential satisfier; otherwise the item goes to `ambiguous` | 37 moved (dev 14 / confirm 23) |
| **Functional equivalence** (`equiv`) | gold + a registry tool with description Jaccard ≥ 0.5 (or same normalised name and Jaccard ≥ 0.3); both Tool IDs are accepted | 112 items (dev 35 / confirm 77) |

**Scoring rules:**
- **`ambiguous` items:** NO_CALL or any flagged candidate counts as correct. They are reported separately and never enter the primary metric.
- **Dataset-labelled NO_CALL** (`nc_irrelevant`; When2Call-test gold removed by the dataset itself in `family`): uses the source dataset's own label.
- **Random fills:** exclude the request's top-50 BM25 registry tools, as in P1-B.

## 2. Known weaknesses of the automatic rules

1. **They are lexical.**
   - **Misses:** a tool can satisfy a request without sharing words with it, and the rules would miss it.
   - **Over-rejection:** the request-match rule also rejects lexically competitive distractors. That is why the fresh sets still carry the lexical shortcut ([P1E_evaluation_independence.md](P1E_evaluation_independence.md) §5).
2. **`nc_near_miss` labels are the least certain.** Its distractors are the gold's nearest neighbours that pass the check. A neighbour may still perform the request (for example a forecast tool for a current-weather request).
3. **`equiv` uses description overlap, not behaviour.** Two tools with similar descriptions may differ in arguments or scope.
4. **Single-author synthetic labels.** For the cross-domain set, the author checked every NO_CALL request against all eight domain tools and dropped arguable ones before freezing. That is still one person's judgement.

## 3. Human-audit packet (prepared, not yet annotated)

**Location:**
- **Packet:** `data/processed/paper1/audit/p1e_audit_packet.csv` (and `.jsonl`). It is local and gitignored because it contains third-party request text.
- **Regeneration:** `python paper1-tool-routing/scripts/p1e_build.py`.
- **Integrity:** the item-id list hash is `c178854a…`, recorded in the freeze record.

**Size:** 150 items, stratified toward the risky labels and drawn from both P1-E splits.

| Stratum | Items |
|---|---:|
| ambiguous | 25 |
| nc_removed | 20 |
| nc_near_miss | 20 |
| nc_irrelevant | 15 |
| equiv | 15 |
| lex_trap | 15 |
| similar | 15 |
| lex_low | 10 |
| family | 10 |
| std | 5 |

**Fields:**
- **Given:** audit id, track, request, candidates (Tool ID: name – description), proposed label.
- **Empty, for the annotator:** `label_correct (y/n)`, `satisfying_tool_ids`, `is_ambiguous (y/n)`, `notes`.

**Instructions for annotators:**
1. Read the request and every candidate. Decide which candidates, if called as the *single* next action, would correctly handle the request. Ignore whether arguments are available.
2. If none would, the correct label is NO_CALL.
3. If more than one would, list them all.
4. If the request is too vague to decide, mark `is_ambiguous = y`.
5. Do not look at model outputs.

**Planned use** (once labels exist):
- estimate the label error rate per stratum, with Wilson CIs;
- re-score the frozen confirm outputs with corrected labels as a sensitivity analysis;
- report whether any P1-E conclusion changes.

## 4. Model-agreement screen (automatic, not ground truth)

A cheap signal of possibly wrong labels: items where three independent routers agree with each other and disagree with the label. The routers are BM25 (dev-fitted threshold), the frozen 7B and the frozen 1.5B with its native format. The counts are in [P1E_final_comparison.md](P1E_final_comparison.md) §6. On confirm, 25 of 1,491 core items (1.7%) are flagged, 20 of them in the family track.

Such items are candidates for review, not errors. Agreement among models is not correctness.

## 5. Consequences for the claims

- **Primary composite** (std, nc_irrelevant, nc_removed, similar, lex_low, family): labels come from the datasets or from checked gold removal. Results are reported as measured, and remain subject to the residual label noise of the source datasets.
- **NO_CALL findings rely partly on checked gold removal** (`nc_removed`, 100 of the 401 confirm NO_CALL core items). They are labelled *provisional pending human audit* wherever they decide a gate.
- **Provisional tracks and `ambiguous`** are reported separately, and no gate depends on them.
