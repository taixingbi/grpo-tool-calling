# Paper 1 — PT-F3: automated failure analysis

**Decision:** D-081.

**Status:**
- **Measured:** automated checks and controlled perturbations only.
- **No human judgement** and **no LLM judge** were used. No item was relabelled or removed.
- **Flagged items** are **provisional**.

**Data:**
- `results/PT_F_comparison.json` (`F3`);
- `paper1-post-training/annotation/pt_f_flags.json` (item ids only, deferred audit list).

**Reference router:** **Kimi K3.1 was not run** on the Paper 1 confirm split (Bedrock blocked), so the frozen Qwen2.5-7B serves as the reference in the SFT-vs-reference analysis. The same script produces the SFT-vs-Kimi analysis once the Kimi run exists (`--kimi-confirm`).

## 1. Who is right where (Paper 1 confirm, 1,688 items; SFT = majority of 3 seeds)

| | 7B correct | 7B wrong |
|---|---:|---:|
| **SFT correct** | 1,493 | **93** |
| **SFT wrong** | 29 | 73 (shared failures) |

**By track** (SFT-only correct / 7B-only correct / both wrong):

| Track | SFT only | 7B only | Both wrong |
|---|---:|---:|---:|
| Hard | 39 | 17 | 50 |
| Unseen tools | 29 | 6 | 6 |
| Seen tools | 15 | 2 | 2 |
| Families | 5 | 1 | 11 |
| NO_CALL | 5 | 3 | 4 |

**Where the failures concentrate:** shared failures sit in the **hard track (50 of 73)** and in unseen-family items (11).

## 2. Failure taxonomy (seed 42 SFT and 7B; all tracks)

| Failure mode | SFT | 7B |
|---|---:|---:|
| Hard: wrong tool, keyword match (BM25) also wrong | 38 | 32 |
| Hard: missed call (said NO_CALL), BM25 wrong | 19 | 40 |
| Unseen / seen tools: missed call while BM25 is right | 8 | 43 |
| Families: unnecessary call (dataset irrelevance label) | 10 | 11 |
| NO_CALL track: unnecessary call | 6 | 9 |
| Wrong tool on non-hard tracks | 1 | 5 |

**Patterns:**
- **The 7B under-calls:** it says NO_CALL for a valid request (missed-call rate 5.5% vs SFT 1.5%).
- **SFT's errors are hard-track wrong-tool choices:** a lexically competitive but different tool.
- **Functionally similar distractors** (description Jaccard ≥ 0.3 between the chosen and the gold tool): **0 cases.** The hard-track distractors were constructed to be dissimilar (Jaccard < 0.25), so this benchmark cannot measure confusion between truly equivalent tools. That is a limitation, not a finding of robustness.

**Possibly ambiguous NO_CALL labels:**
- **The flag:** NO_CALL items where all three SFT seeds and the 7B call **the same** tool.
- **Count:** **12 items**: 9 unseen-family (dataset irrelevance), 2 NO_CALL irrelevance, 1 gold removal.
- **Status:** flagged as provisional, not relabelled. Even if all were label errors, primary accuracy would change by at most 0.9 pp.

## 3. Lexical shortcut and position

**BM25 agreement:**
- **Where it fails:** the per-item BM25 router picks the gold on only 22% of hard items, and SFT's errors concentrate where BM25 is wrong.
- **What SFT gains there:** on tool items where BM25 is wrong, SFT reaches 77.9% vs base 58.6% (PT-R7).

**Gold position on K = 10 items** (first 3 / middle 4 / last 3, accuracy):

| Method | First 3 | Middle 4 | Last 3 |
|---|---:|---:|---:|
| Base | 87.4 | 83.2 | 82.5 |
| SFT | 93.9 | 90.9 | 93.8 |
| 7B | 89.0 | 87.7 | 88.2 |

At K = 10 the trained router shows no position trend. For the strong effect at K = 100, see PT-F2.

## 4. Controlled perturbations (separate from the frozen benchmark; primary composite, 1,388 items; labels unchanged)

Δ = perturbed − original accuracy, pp, with 95% CI:

| Router | Original | Name masking | Order permutation | Lexical-overlap removal |
|---|---:|---:|---:|---:|
| Base | 90.2 | **−15.5** [−17.8, −13.1] | −1.6 [−3.3, +0.1] | −7.3 [−8.9, −5.8] |
| **SFT s42** | 97.7 | **−0.9** [−1.6, −0.1] | −0.4 [−0.9, +0.1] | −5.0 [−6.3, −3.8] |
| GRPO s42 | 94.7 | −4.7 [−6.1, −3.2] | +0.1 [−0.9, +1.1] | −5.1 [−6.5, −3.8] |
| SFT + GRPO | 97.3 | −0.5 [−1.2, +0.2] | −0.3 [−0.8, +0.2] | −5.5 [−6.8, −4.2] |
| Frozen 7B | 94.5 | −1.0 [−2.1, 0.0] | +0.2 [−0.7, +1.2] | **−9.9** [−11.6, −8.3] |

**What each perturbation does:**
- **Name masking:** every tool name becomes `tool_01` … `tool_K`; routing must use the descriptions.
- **Lexical-overlap removal:** every description word that also appears in the request is deleted.
- **Paraphrasing:** not done; it would need an LLM rewriter, which this round excluded as an unverifiable labeller.

**Findings:**
- **SFT made the 1.5B independent of tool names:** −0.9 pp vs −15.5 pp for the base under masking, and as robust as the 7B.
- **Lexical overlap matters for every router:** removing request-description overlap costs SFT 5.0 pp and the 7B 9.9 pp. SFT relies on keyword overlap **less** than the 7B, but not zero.
- **Order permutation at K ≤ 20** has no measurable effect on trained routers.

## 5. Deferred human-audit packet (not requested, not performed)

**Contents of `paper1-post-training/annotation/pt_f_flags.json`** (ids only):
- 12 possibly ambiguous NO_CALL items;
- SFT-correct / reference-wrong and reference-correct / SFT-wrong cases;
- shared failures.

These complement the existing packet (1,060 hard and NO_CALL items). No annotation exists.
