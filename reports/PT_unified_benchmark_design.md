# Paper 1 — Unified Tool Routing Benchmark design (UTRB-v1)

**Decision:** D-093.

**Canonical directory:** [paper1-post-training/benchmark/](../paper1-post-training/benchmark/README.md). It holds the policy, protocols, metric definitions, scripts, manifests, registries, tables and reproduction steps.

## Policy (permanent)

1. **One fixed primary benchmark:** UTRB-v1, for every cross-model and cross-method comparison, including every future training method. It is never replaced when a method changes.
2. **One independent, sealed final confirmation benchmark:** N2-confirm2, with 609 eligible requests. It is evaluated once, after the full set of methods and protocols is frozen, and only with explicit approval.
3. **Optional diagnostic sets:** N9 diag, the legacy PT and Baseline sets. They supplement the primary benchmark and never replace a primary cell.
4. **Separate training and development data:** thresholds, prompts, checkpoints and hyperparameters use development data only.

## Choice of the primary pool

Existing items are reused rather than building another dataset. Candidates, against the brief's coverage list:

| Requirement | Baseline confirm | PT test / PT-R1 | Scale set | **N2 eval** | N9 diag | Confirm2 |
|---|---|---|---|---|---|---|
| Standard routing + NO_CALL | yes | yes | yes | **yes** (147 NO_CALL requests) | no NO_CALL | sealed |
| Hard semantic discrimination (density ≥ 5 distractors at cosine ≥ 0.70) | 21% | ≤ 0.6% | 37% | **38%** | 40% (controlled) | sealed |
| Unseen tools | yes (P1-B unseen) | yes | partly | **yes** (test-unseen golds) | no | sealed |
| Held-out families | P1-B families | partly | no | **yes** (N2 families) | no | sealed |
| K = 5–100, matched requests across K | scale track only | no (K ≤ 10) | yes | **yes** (all 600 requests × 5 K) | yes | sealed |
| Clean vs all training sets | 83 near-duplicates vs PT SFT | 42–51 vs PT SFT | 5 | **32 requests (excluded)** | clean, seen only | sealed |
| Existing predictions, same protocol | P1-B / mixed | PT-era only | PT-era + Kimi | **10 checkpoints joint, 9 forced** | none | none (by rule) |

**N2 eval is the only existing pool that meets every coverage requirement.**
- **Coverage:** NO_CALL, hard discrimination, unseen tools, held-out families, K = 5–100 with the same requests at every K, and density variation.
- **Predictions:** it already has same-protocol predictions for most models.
- **Cleanliness:** after removing the 32 requests that overlap the union of all training data, it is clean at request level for every registered model.
- **Why not concatenate:** concatenating historical sets would mix protocols (P1-B vs R_name), mix K designs, and double-count the scale set, which is part of the Baseline confirm.

## UTRB-v1 specification

- **Items:** the N2 eval items, unchanged (ids, request, candidates, descriptions, order; source sha256 fcd48820…). The manifest `manifests/utrb_v1.json` lists the **2,840 included item ids** (568 requests × K = 5, 10, 20, 50, 100), the 32 excluded requests with reasons, and per-item annotations.
- **Tracks** (requests): seen tool 134, unseen tool 145, held-out family 142, NO_CALL 147.
- **Distractor density:** density70 = distractors with bge-m3 cosine ≥ 0.70 to the gold. **High density** = the top tercile within each K; the cuts are > 2, 4, 8, 14, 14 at K = 5, 10, 20, 50, 100, giving 456 tool items.
- **Annotations (not exclusions):**
  - ambiguity flag (465 items; the N2 rule);
  - unseen-tool functional alias (80 items, excluded from the unseen-tools column);
  - held-out family (710 items).
- **Status:** development-era, previously inspected. **Not** an untouched confirmation set.
- **Protocols:** joint routing, forced choice, calibrated routing, native tool calling and traditional routers are kept separate (see the benchmark README).
- **Rule:** **a model appears in a column only with COMPLETE identical-item predictions.**

## Deduplication and provenance

- **Requests:** 600 unique pids and no duplicate templates in the pool.
- **Candidate variants:** the five K variants of a request are one cluster for every CI (request-clustered bootstrap), never independent observations.
- **Aliases:** unseen-track functional aliases of trained tools are annotated and excluded from the unseen column.
- **Cross-dataset sharing:** none with other evaluation sets (pid and template overlap with every other set = 0).
- **Provenance:** source (xlam60k, xlam-irrelevance, When2Call train, glaive-v2) and licence (CC BY 4.0 2,980 / Apache 2.0 20 rows in the pool) are kept per item.

## What UTRB-v1 cannot do (stated, not worked around)

- **Kimi forced choice:** Bedrock exposes no constrained decoding, so Kimi has joint routing only.
- **API call scores:** Kimi has no log-probs, so call AUROC is not comparable for API models.
- **NO_CALL label quality:** the NO_CALL track inherits N2's rule-derived labels, and N2 / N9-trained arms trained on the same NO_CALL construction ([contamination audit](PT_unified_contamination_audit.md)).
- **Confirmatory status:** it has been inspected. The final confirmation is confirm2.
