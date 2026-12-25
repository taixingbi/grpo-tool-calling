# Paper 1 — N2: contamination and label audit

**Decision:** D-085.

**Status:** **passes** (`paper1-post-training/data/pt_n2_audit.py` → `results/PT_N2_audit.json`; exit code 0).

## Audit history

- **First audit:** **failed**. 10 eval and 9 dev held-out-family golds appeared among N2 training candidates, because the registry holds several entries per tool name with different descriptions, and only some fell in a held-out cluster.
- **Fix:** the hold-out was made name-level (all entries of a name held out).
- **Second audit:** passes. Both are recorded here.

## Results

| Check | Eval | Dev |
|---|---:|---:|
| Source row (pid) shared with N2 training / any Paper 1 split / any Baseline file | 0 / 0 / 0 | 0 / 0 / 0 |
| Exact request text shared with any training request (N2 or Paper 1) | 0 | 0 |
| Request skeleton (template) shared with any training request | 0 | 0 |
| Skeleton shared with Paper 1 dev / test / confirm | 0 | 0 |
| Word-trigram near duplicate (≥ 0.6) of a training request | 0 | 0 |
| Eval vs dev: pid / skeleton overlap | 0 / 0 | — |
| Unseen-tool golds present in **any** training candidate list (N2 or Paper 1) | 0 of 93 | 0 of 59 |
| Held-out-family golds in N2 training candidates | 0 of 103 | 0 of 67 |
| Held-out-family golds in **original Paper 1** training candidates | **103 of 103** | 67 of 67 |

**Caveat from the last row:** for the original conventional SFT / GRPO checkpoints, the "unseen family" track is **not unseen**. It is unseen only for N2-trained arms.

**Labels** (all six files):
- 0 items without exactly one gold candidate;
- 0 NO_CALL items with a gold;
- 0 duplicate candidate names;
- 0 distractors equivalent to the gold under the hard-track rule.

**Matched control and curriculum:**
- `train_ctrl` has the same requests, labels, gold tools and K as `train_hn` (0 mismatches);
- `train_hn_cur` is a permutation of `train_hn`.

**Ambiguity flags** (kept, not relabelled):

| File | Flagged items |
|---|---:|
| `train_hn` | 425 |
| `grpo_pool_hn` | 126 |
| `dev` | 135 |
| `eval` | 485 |
| `train_ctrl` | 8 (random distractors rarely come close to the gold) |
