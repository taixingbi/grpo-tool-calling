# Paper 1 — PT-R7: generalisation and robustness (Qwen2.5-1.5B)

**Decision:** D-078 / D-079.

**Status:** **measured**; descriptive unless marked as a gate.

**Data:**
- `results/PT_replication_comparison.json` (confirm / test tracks, position);
- `results/PT_R1_audit.json` (test audit);
- tags from `paper1-post-training/eval/pt_r_subsets.py`.

**Values:** 3-seed means for SFT and GRPO; seed 42 for D.

## 1. Accuracy by track (confirm, fresh and sealed)

| Track (n) | Base | SFT | GRPO-C | SFT → GRPO | Frozen 7B |
|---|---:|---:|---:|---:|---:|
| Seen tools (400) | 93.8 | 98.8 | 96.2 | 99.3 | 95.8 |
| Unseen tools, all (500) | 93.4 | 97.3 | 95.2 | 97.0 | 93.0 |
| Unseen, functional aliases removed (343) | 93.9 | 97.4 | 95.8 | 97.1 | 93.3 |
| Unseen, novel functionality (114; description Jaccard < 0.3 to every trained tool) | 94.7 | 96.8 | 96.5 | 97.4 | 94.7 |
| Unseen request families (88) | 80.7 | 85.6 | 83.3 | 83.0 | 81.8 |
| NO_CALL, dataset irrelevance (240) | 83.3 | 97.9 (s42) | 90.4 (s42) | 97.9 | 97.1 |
| NO_CALL, checked gold removal (160; provisional) | 86.9 | 99.4 (s42) | 97.5 (s42) | 100.0 | 98.8 |
| Hard semantic distractors (300; provisional) | 56.3 | **76.8** | 63.6 | 78.3 | 70.3 |
| Tool items where BM25 is wrong (285) | 58.6 | **77.9** (s42) | 64.9 (s42) | 76.1 | 71.2 |

**Paired differences vs base on confirm** (3-seed mean, 95% CI):

| Subset | SFT − base | GRPO − base |
|---|---|---|
| Unseen tools | +3.9 [+1.8, +6.1] | +1.8 [+0.4, +3.3] |
| Unseen, novel functionality | +2.1 [−1.2, +5.6] | +1.8 [−0.9, +5.0] |
| Unseen families | +4.9 [+0.8, +9.9] | +2.7 [−1.1, +7.2] |
| Hard | **+20.4** [+15.8, +25.0] | +7.2 [+4.0, +10.3] |
| BM25-wrong tool items | **+17.0** [+12.3, +21.8] | +4.8 [+1.6, +8.1] |

**On the opened test (replication, larger n):**

| Subset | SFT − base | GRPO − base |
|---|---|---|
| Unseen novel functionality (n = 165) | +7.1 [+2.6, +11.9] | +6.1 [+2.2, +10.3] |
| Unseen families (n = 400) | +11.75 [+7.9, +15.7] | +6.75 [+4.2, +9.4] |
| Hard (n = 400) | +12.0 [+8.0, +16.2] | +3.5 [+0.9, +6.3] |
| BM25-wrong tool items (n = 402) | +9.3 [+5.1, +13.6] | +1.9 [−0.8, +4.6] |

### Unseen names vs unseen functionality
- **The base is already at about 93% on unseen tools** (confirm), and BM25 alone gets 94%. Most "unseen" items are solvable by keyword overlap.
- **Novel functionality on confirm:** the gain on the small novel subset (n = 114) is not resolved (CIs include 0).
- **Novel functionality on test:** SFT and GRPO improve it by about +6–7 pp (CIs exclude 0).
- **Functional aliases do not explain the gain:** SFT's unseen-tool gain survives their removal on both splits.

### Keyword dependence
- **SFT reduces it:** where BM25 picks the wrong tool, SFT gains +17.0 pp (confirm) and +9.3 pp (test) over the base. On the hard track it gains +20.4 / +12.0 pp.
- **GRPO from base helps far less:** +4.8 / +1.9 pp. This is the largest qualitative difference between the methods.
- **Caveat:** hard-track labels are rule-derived and not human-verified (provisional).

## 2. Candidate-position bias (test seen / unseen items, gold first vs last of 10; descriptive)

| Arm | Seen: first / last | Gap (pp, 95% CI) | Unseen: first / last | Gap (pp, 95% CI) |
|---|---|---|---|---|
| Base | 99.2 / 78.2 | +21.0 [+17.6, +24.6] | 99.5 / 76.7 | +22.8 [+19.5, +26.2] |
| SFT (adapter) | 98.4 / 99.0 | −0.6 [−1.6, +0.2] | 97.0 / 97.8 | −0.8 [−2.2, +0.5] |
| SFT merged (the arm-D base) | 98.4 / 99.2 | −0.8 [−1.8, 0.0] | 96.7 / 97.8 | −1.2 [−2.5, +0.2] |
| **SFT → GRPO (arm D, merged SFT + GRPO-D adapter)** | 98.0 / 98.6 | **−0.6** [−1.6, +0.4] | 96.3 / 97.2 | **−0.8** [−2.2, +0.5] |
| SFT → GRPO filtered (D2) | 98.2 / 98.6 | −0.4 [−1.4, +0.6] | 97.0 / 97.2 | −0.2 [−1.5, +1.2] |
| GRPO from base, 150 steps | 99.0 / 90.8 | +8.2 [+5.8, +11.0] | 98.7 / 91.3 | +7.3 [+5.3, +9.5] |
| GRPO from base, 300 steps | 98.8 / 93.4 | +5.4 [+3.4, +7.6] | 99.0 / 92.8 | +6.2 [+4.3, +8.2] |

**The missing arm-D measurement is now complete:**
- the merged-SFT base plus the GRPO-D adapter keeps SFT's position robustness;
- the merged SFT reproduces the adapter's gaps.

**Conclusion:** post-training with labels removes the base model's last-position bias; GRPO from base removes about two thirds of it.

## 3. Candidate-set scalability

**Not measured in this session.** The K = 2 / 5 / 10 / 20 variants of the test items are built (`paper1-post-training/data/pt_kscale.py`), but their evaluation belonged to window R2, which was cancelled.

**No claim:** about trained-model behaviour with larger candidate sets, or about enterprise registries.
