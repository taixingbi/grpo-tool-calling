# Paper 1 (post-training) — dataset audit (PT-A)

**Build:** [`pt_build.py`](../paper1-post-training/data/pt_build.py); audit: [`pt_audit.py`](../paper1-post-training/data/pt_audit.py) → [`results/PT_dataset_audit.json`](../results/PT_dataset_audit.json).

**Freeze:** [`data/manifests/derived/pt_bench.json`](../data/manifests/derived/pt_bench.json) (seed 41001).

**Version:** `pt_bench` v1 (2026-12-25).

## 1. Splits

| Split | Items | sha256 (prefix) | Contents |
|---|---:|---|---|
| train_sft | 8,000 | `7ddc29f4` | std 3,600 · similar distractors 1,200 · dataset NO_CALL 2,000 · checked gold-removed NO_CALL 1,200; K ∈ {5, 10, 15, 20} |
| train_grpo | 3,000 | `56ba691d` | the same mix; rows disjoint from train_sft |
| dev | 837 | `070e20e6` | seen_tool 250 · unseen_tool 161 · nocall 250 · family 101 · hard 75 |
| test | 2,400 | `cf5cadb7` | seen_tool 500 · unseen_tool 600 · nocall 500 (300 dataset + 200 checked removal) · family 400 (214 tool / 186 NO_CALL) · hard 400 |

**Dev shortfalls** (fewer eligible rows than targeted) are in unseen_tool (161 / 250), family (101 / 150) and hard (75 / 150). Test is complete.

## 2. Independence from the Baseline

**The former reservation is not assumed clean (D-069).** Every tool name that appears in **any** Baseline file (P1-B train / dev / confirm, P1-E dev / confirm / cross-domain) is treated as exposed:
- **Exposed reserved names:** 11 of the 659 names in the reserved group.
- **Removed:** 307 rows whose gold is one of those names, and 1,534 rows that offer one.

| Check | Result |
|---|---:|
| Rows used by any Baseline evaluation item | excluded (16,870) |
| Exact request overlap, test vs any Baseline file | 0 |
| Template (skeleton) overlap, test vs Baseline evaluation | 0 (443 test candidates dropped for template or text duplication) |
| Template overlap, train vs dev / test, dev vs test | 0 / 0 / 0 |
| Exact overlap, train vs dev / test | 0 / 0 |
| Near duplicates of train (trigram Jaccard ≥ 0.6), dev / test | 0 / 0 (321 / 211 dropped while building) |
| Duplicate request texts within dev / test | 0 / 0 |
| Unseen-tool test gold names appearing anywhere in training | 0 (asserted) |
| Training candidates outside the seen tool group | 0 (asserted) |

**Dev** is drawn from the Baseline *evaluation regions* (templates shared with Baseline items: 141). It is used only for selection, never for results.

**The P1-B supervised-LR training rows** (never used to train or evaluate an LLM) are allowed in training.

## 3. Leakage and contamination

| Issue | Finding | Handling |
|---|---|---|
| Tool-name leakage (unseen tools) | 0 | — |
| Functional aliases | 184 / 600 unseen-tool test golds (and 44 / 161 dev) have a description with token-Jaccard ≥ 0.5 to some training tool: unseen name, seen function | tagged (`gold_alias_of_train_tool`); "unseen function" accuracy reported without them |
| Request-family leakage | training sources are xLAM, xLAM-irrelevance, When2Call-train and Glaive only; the family track is BFCL v4 + When2Call-test | 60 of 400 family items offer a tool whose name also occurs in training (reported) |
| Historical project SFT (Phases 2–4H) | 6,248 train / 594 dev / 1,727 test rows were in historical SFT data | **irrelevant to the arms** (all start from the pinned base model, never from historical checkpoints); recorded |
| Pretraining exposure of the base model | unknown (public datasets) | limitation; affects all arms equally |

## 4. Labels

| Item | Finding |
|---|---|
| NO_CALL from gold removal | kept only if no remaining candidate passes the Baseline `could_satisfy` check |
| Quarantined as ambiguous | 344 (train_sft) + 118 (train_grpo) + 16 (dev) + 14 (test) |
| Dataset NO_CALL | xLAM-irrelevance / When2Call / Glaive / BFCL-irrelevance labels as published |
| Functionally equivalent distractors | excluded everywhere (P1-B equivalence rule) |
| Hard track | its distractors must be dissimilar to the gold (description Jaccard < 0.25, name Jaccard < 0.34) but may match the request lexically. **Labels provisional:** a lexically close distractor may sometimes serve the request; no human audit |
| Human annotation | **none**. No finding is described as human-validated |

## 5. Shortcuts and position

| Measure | Value |
|---|---|
| Gold = BM25 top-1 | train 95–96%; test seen 95.8%, unseen 96.3%, family 92.1%, **hard 19.3%**; dev hard 16.0% |
| Hard track | the only split where keyword matching alone fails, by construction (some distractor matches the request at least as well as the gold) |
| Gold position | roughly uniform over the 10 positions in seen / unseen / hard (32–73 per decile); family items keep their original, often very small candidate sets (K = 1–2 for many BFCL items), so their gold is usually first |

## 6. Provenance and licences

- **Sources and licences:** xLAM-60k (CC-BY-4.0), xLAM-irrelevance (CC-BY-4.0), When2Call (CC-BY-4.0), Glaive v2 (Apache-2.0), BFCL v4 (Apache-2.0); see the Baseline P1-A audit.
- **Not published:** no third-party rows are published; only hashes, counts and code are committed.
