# Paper 1 — Unified contamination audit

**Decision:** D-093.

**Code:** `paper1-post-training/benchmark/utrb_audit.py` and `utrb_build.py`, producing `results/UTRB_contamination.json` and `manifests/utrb_v1.json`.

**Confirm2 and N9 diag** are read only to count overlaps. Only counts and pids are written; no request text, label or prediction is used.

## Rules

**Request level.** A benchmark request overlaps a training set if any of these holds:
- the same pid;
- the same normalised text;
- the same template skeleton;
- trigram Jaccard ≥ 0.5 with any training request;
- TF-IDF cosine ≥ 0.80.

These are the N8 thresholds; they are stricter than N2's construction-time rule (trigram ≥ 0.6). For the primary benchmark the TF-IDF check is applied **in both directions**, because N9 found a match that a one-directional check missed.

**Tool level.** Each benchmark gold is checked for appearing as a training gold, or anywhere in a training candidate list.

**Training sets audited** (the union covers every model in the registry):

| Training set | Used by |
|---|---|
| PT `train_sft` | original SFT, all seeds, P1200 / P2400 |
| PT `train_grpo` | GRPO C, C300, seeds; SFT → GRPO; filtered GRPO (subset) |
| N2 `train_hn`, `train_ctrl`, `train_hn_cur` | the three N3 SFT arms |
| N2 `grpo_pool_hn` | N4 GRPO arms (with `train_hn`) |
| N9 `train` | prepared, not trained |
| Baseline `bench/train` | the CPU supervised baseline |

## Request-level overlap (requests with any overlap / independent requests)

| Dataset (requests) | pt_sft | pt_grpo | n2_hn | n2_ctrl | n2_cur | n2_grpo_pool | n9_train | baseline_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_confirm (4,400) | 83 | 33 | 51 | 51 | 51 | 10 | 50 | 90 |
| pt_test (2,400) | 51 | 20 | 25 | 25 | 25 | 10 | 28 | 62 |
| pt_confirm_r1 (1,688) | 42 | 22 | 29 | 29 | 29 | 10 | 26 | **244 (194 same pid)** |
| scale set (300) | 5 | 3 | 3 | 3 | 3 | 2 | 3 | 7 |
| n2_eval (600) | 17 | 11 | 9 | 9 | 9 | 5 | 13 | 22 |
| n9_diag (396) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| confirm2 (610) | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 1 |

**Reading the table:**
- **No exact matches outside one case:** apart from PT-R1 vs Baseline train, every match is by trigram or TF-IDF near-duplication. No pid, exact-text or template matches occur.
- **Legacy benchmarks are not clean under these stricter rules:**
  - PT test: 51 requests vs original SFT data.
  - PT-R1 confirm: 42 vs original SFT data, and 194 requests are in the Baseline training split by pid. The latter affects only the CPU supervised baseline.
  - The legacy results stay as published, with this caveat.
- **N9 diag:** clean against everything.
- **Confirm2:** one request (p034485) overlaps PT SFT, the N2 SFT sets and Baseline train. It is already registered for exclusion, leaving **609** eligible requests.

## Tool-level exposure (benchmark tool items whose gold appears in a training candidate list)

| Dataset (tool items) | pt_sft | pt_grpo | n2_* | n9_train | baseline_train |
|---|---:|---:|---:|---:|---:|
| baseline_confirm (4,002) | 1,571 | 1,571 | 1,259 | 1,259 | 1,571 |
| pt_test (1,714) | 723 | 723 | 571 | 571 | 723 |
| pt_confirm_r1 (1,244) | 553 | 553 | 458 | 458 | 553 |
| n2_eval (2,250) | **1,500** | **1,500** | **750** | **750** | 1,500 |
| n9_diag (5,940) | 5,940 | 5,940 | 5,940 | 5,940 | 5,940 |
| confirm2 (1,525) | 690 | 690 | 535 | 535 | 690 |

**Unseen-tool tracks.** In every dataset the exposed golds are exactly the seen-track (and family) golds, so unseen-track golds never appear in any training candidate list. In UTRB-v1, 80 unseen items (16 requests) have a gold that is a functional alias (bge-m3 cosine ≥ 0.88) of some training gold. These are excluded from the unseen-tools column.

**Held-out families.** On N2 eval, PT-era training (original SFT / GRPO, Baseline train) contains the held-out-family golds: 1,500 = seen + family. The N2 and N9 training sets exclude them (750 = seen only).
- **Consequence:** the held-out-family column is a valid held-out measurement **only** for N2 / N9-trained models. For PT-era models it is marked † (training contamination).
- **Confirm2:** the same pattern holds (690 vs 535).

**N9 diag** is seen-tool only by design.

## Primary benchmark exclusions (UTRB-v1)

| | Requests | Items |
|---|---:|---:|
| N2 eval pool | 600 | 3,000 |
| Excluded: overlap with the union of all training sets (trigram 26, TF-IDF 3, TF-IDF reverse direction 3) | 32 | 160 |
| Excluded: duplicate template inside the pool | 0 | 0 |
| **UTRB-v1** | **568** | **2,840** |

**How the exclusions were applied:**
- **Whole requests:** a request is removed at all five K, so the design stays matched across K.
- **Recorded:** the excluded pids and reasons are in the manifest (`excluded_pids`, `excluded_detail`).
- **N9 train included:** the exclusion covers the prepared N9 training data, so N9 arms can later be compared on UTRB-v1 without re-auditing.

**Track balance after exclusion:**

| Track | Requests |
|---|---:|
| Seen tool | 134 |
| Unseen tool | 145 |
| Held-out family | 142 |
| NO_CALL | 147 |

## Remaining caveats

- **Kimi K3.1 and the 7B:** their pre-training data is unknown. Request-level contamination for them cannot be audited.
- **NO_CALL distribution match:** the UTRB NO_CALL track uses N2's construction (dataset-irrelevance rows with plausible tools, and gold-removed rows). N2- and N9-trained arms saw NO_CALL rows of the same construction in training, which favours them on NO_CALL. This is a distribution match, not item contamination, and it is reported with every NO_CALL comparison.
- **Inspected benchmark:** UTRB-v1 has been inspected (N2 eval since D-086), so it is a development-era benchmark. Confirmatory claims require confirm2.
