# Paper 1 — N2: hard-negative dataset construction

**Decision:** D-085.

**Status:** built and audited.

**Artefacts:**
- script: `paper1-post-training/data/pt_n2_build.py` (seed 85001);
- manifest: `data/manifests/derived/pt_n2.json`;
- data: `data/processed/pt/n2/` (gitignored: third-party text);
- tokenised inputs: `paper1-post-training/train/pt_n2_make_inputs.py`, manifest `pt_n2_inputs.json`.

## Sources and eligibility

**Training requests:**
- **Source:** only rows already used as Paper 1 *training* items (`train_sft` for SFT, `train_grpo` for the GRPO pool), i.e. training-region rows.
- **Golds:** seen-group tools only.
- **Excluded:** no confirm or test item and no evaluation error is used.
- **Held-out families:** 580 SFT and 193 GRPO candidate requests were skipped because their gold belongs to a held-out family.

**Held-out tool families:**
- **Clustering:** k-means (k = 40, seed 85001) over bge-m3 embeddings of all 6,444 registry tools.
- **Held out:** 4 clusters of 40–200 seen tools, chosen at random. They are extended **by tool name** (the registry has several entries per name), giving 1,084 tools (756 of them seen-group).
- **Effect:** none appears in any N2 training item, as gold or distractor.

**Evaluation requests:**
- **Rows:** never in any Paper 1 or Baseline split.
- **Exclusions:** skeleton-disjoint from every training request and from every earlier evaluation request; no word-trigram near duplicate (≥ 0.6) of any training request.
- **Sources:**
  - unseen tools: the reserved region, test-unseen tool group, never trained, never shown in the Baseline;
  - seen tools, held-out families and NO_CALL: training-region rows never trained on.

## Candidate construction

**K distribution (training):** {5: 20%, 10: 30%, 20: 25%, 50: 15%, 100: 10%}.

| Distractor type | Mining | Share of the K − 1 distractors (hard mix) |
|---|---|---:|
| Semantic | the gold tool's nearest tools by bge-m3 cosine | about 40% |
| Lexical | BM25 top tools for the request | about 20% |
| Random | uniform over the allowed pool | the rest (control: 100%) |

**Validity:**
- **Rejected distractors:** every distractor must not be name-equal to the gold, must have description Jaccard < 0.25 and name Jaccard < 0.34 (the Paper 1 hard-track rule), and must have cosine < 0.88.
- **Flagged items:** an item with any distractor at cosine 0.80–0.88 is **flagged** as possibly ambiguous, never relabelled.

**NO_CALL items:**
- **Dataset-irrelevance rows:** BM25-plausible + random tools.
- **Gold-removed rows:** the removed gold's semantic neighbours that pass validity; **provisional** labels.

**Order and IDs:** fresh random Tool IDs and shuffled order per item.

**Shortcut checks** (`results/PT_N2_audit.json`):
- the mean relative gold position is 0.48–0.53 at every K;
- the NO_CALL share is equal across K (train 41–43%; eval 25%);
- the K distribution is equal across labels.

## Datasets

| File | Items | Requests | Composition | K | Flagged |
|---|---:|---:|---|---|---:|
| `train_hn` | 4,000 | 4,000 | 2,287 tool (std 1,714 + similar 573) / 1,713 NO_CALL (irrelevance 1,175 + gold removal 538) | 738 / 1,212 / 985 / 644 / 421 | 425 |
| `train_ctrl` | 4,000 | the same requests | the same labels, gold and K; **random** distractors | same | 8 |
| `train_hn_cur` | 4,000 | the same | `train_hn` ordered by K, then mean gold–distractor cosine (easy → hard); trained without shuffling | same | 425 |
| `grpo_pool_hn` | 1,200 | 1,200 (disjoint from `train_hn`) | the hard mix | 234 / 354 / 310 / 163 / 139 | 126 |
| `dev` | 960 | 320 (80 per track) | seen / unseen tools / held-out families / NO_CALL; each at K = 5, 20, 100 | 320 each | 135 |
| **`eval`** (sealed) | 3,000 | 600 (150 per track) | the same tracks; **the same request at all of K = 5, 10, 20, 50, 100** | 600 each | 485 |

**Tokens** (R_name prompt, Qwen tokenizer):

| Set | Total | Mean / max per example |
|---|---:|---|
| `train_hn` | 2.71 M | 679 / 2,434 |
| `train_ctrl` | 2.64 M | — |
| Original Paper 1 SFT set | 3.01 M | — |

**Not done:**
- **No human annotation:** flagged items are preserved for the deferred audit packet.
- **Eval NO_CALL composition:** the eval NO_CALL track holds dataset-irrelevance rows only; gold-removed NO_CALL appears only in training.
