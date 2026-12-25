# Paper 1 — N1: failure mechanisms (existing predictions, probes and logs; no new runs)

**Decision:** D-084.

**Status:** measured, descriptive.

**Data and script:**
- data: `results/PT_N1_failure_mechanisms.json`;
- script: `paper1-post-training/eval/pt_n1_failure.py`.

**Embeddings:** bge-m3 tool embeddings, i.e. the Baseline cache plus 931 reserved-group tools embedded on the node CPU in fp32. The cache is fp16 GPU; the difference is negligible for cosine ranks.

## 1. Wrong-tool errors are semantic near-misses (Paper 1 confirm; almost all on the hard track)

| Router | Wrong-tool errors | Chosen = the **most gold-similar** distractor | Chosen in the top 3 by gold similarity | cos(gold, chosen) vs median cos(gold, distractor) | Gold in the last quarter of the list | BM25 agrees with the gold |
|---|---:|---:|---:|---|---:|---:|
| SFT s42 / s43 / s44 | 45 / 49 / 52 | 58 / 53 / 54% | 89 / 80 / 81% | 0.68–0.69 vs 0.58 | 13–17% | 13–16% |
| GRPO s42 | 83 | 58% | 76% | 0.67 vs 0.57 | 19% | 25% |
| Base | 88 | 51% | 71% | 0.65 vs 0.57 | 21% | 25% |
| Frozen 7B | 46 | 48% | 83% | 0.69 vs 0.59 | 24% | 26% |
| Kimi K3.1 | 26 | **65%** | **96%** | 0.71 vs 0.60 | 15% | 12% |

**Expected rates if errors were unrelated to similarity:** rank 1 = 1 / (K − 1) ≈ 11% at K = 10; last quarter ≈ 25%.

**Reading:**
- **Semantic confusion, not position bias:** SFT's errors are the distractor most semantically similar to the gold (5× chance). The gold is *under*-represented at the end of the list.
- **Not lexical overlap:** the hard track was built so that keyword matching fails.
- **Kimi** makes far fewer errors, and those it makes are even more concentrated on the most gold-like tool.
- **Possible label ambiguity:** hard distractors were filtered only by description Jaccard < 0.25 and name rules, not by semantic equivalence. A cosine of about 0.7 with the gold means some "errors" may be genuinely ambiguous candidates. This is unverified (no human labels).

## 2. At large K, errors become diffuse and show a recency pull (Baseline scale, matched interface)

| Router | K | Wrong-tool errors | Chosen = most gold-similar | Chosen in top 3 | Chosen in last quarter | Gold in last quarter |
|---|---:|---:|---:|---:|---:|---:|
| SFT s42 | 20 | 39 | 28% | 69% | 31% | 26% |
| SFT s42 | **100** | 58 | 22% | **45%** | **38%** | 14% |
| GRPO s42 | 100 | 80 | 14% | 31% | 18% | 19% |
| Base | 100 | 83 | 10% | 25% | 19% | 22% |
| Frozen 7B | 100 | 66 | 23% | 42% | 36% | 17% |
| Kimi | 100 | 30 | 30% | 43% | 20% | 20% |

**Reading:**
- **More than near-miss confusion:** at K = 100 more than half of SFT's wrong picks are *not* among the three most gold-like tools. Large candidate lists add errors beyond semantic confusion (long-context selection).
- **A mild recency attraction for SFT and the 7B:** 36–38% of chosen tools sit in the last quarter. This does not appear for Kimi.

## 3. Reward signal and coverage (dev probes, n = 8 samples at T = 1; GRPO pool composition)

| Checkpoint | Track | Gold in ≥ 1 of 8 samples | All correct | Mixed | All wrong |
|---|---|---:|---:|---:|---:|
| SFT | seen | 99.6% | 92% | 8% | 0.4% |
| SFT | NO_CALL | 98.8% | 84% | 14% | 1.2% |
| SFT | unseen families | 92% | 58% | 34% | 8% |
| SFT | **hard** | **85%** | 48% | **37%** | 15% |
| GRPO-C 300 | hard | 79% | 52% | 27% | 21% |
| Base | hard | 71% | 28% | 43% | 29% |

**GRPO pool used so far:**
- tracks: std 1,350, similar 450, nc_irrelevant 750, nc_removed 450;
- K: 5 / 10 / 15 / 20 only.
- **No hard (lexical / semantic competitor) items and no K > 20.**

**Reading:**
- **The signal exists where the errors are:** on hard items SFT has mixed groups 37% of the time, and the gold appears in a sample for 85% of them. GRPO would receive signal on exactly the hard decisions, **but they were never in its pool.**
- **Saturation (PT-R6) is a property of the pool,** not only of the method.
- **Labels are needed for the rest:** 15% of hard items are all-wrong for SFT, so they cannot be learned from SFT samples alone.

## 4. Exploration

| Run | Entropy estimate at start → end (nats per sampled token) |
|---|---|
| GRPO from base | 0.133 → 0.098 |
| GRPO from SFT | **0.028** → 0.037 |
| Filtered (D2) | 0.347 → 0.028 |

After SFT, sampling at T = 1 is nearly deterministic; the outputs are 3–4 tokens. Exploration is limited by low entropy, not by sampling temperature alone.

## 5. Failure taxonomy (Paper 1 + Baseline scale; SFT router)

| Class | Share of SFT errors | Evidence |
|---|---|---|
| F1 semantic near-miss (a gold-like distractor chosen) | **dominant on hard** (about 55% top-1, about 85% top-3) | §1 |
| F2 large-K diffuse selection error (not a near-miss; recency pull) | dominant at K = 100 (> 50% outside the top 3; 38% last quarter) | §2 |
| F3 over-call on unseen-family irrelevance items | about 10 per seed | PT-F3 |
| F4 missed call on hard items | 19 (s42) | PT-F3 |
| F5 possibly ambiguous labels | 12 NO_CALL flags; an unknown share of F1 | PT-F3, §1 |
| Position bias at K ≤ 20 | **not a cause** (gold under-represented in last positions) | §1 |
| Lexical shortcut | not a cause on hard (BM25 agrees 13%) | §1 |

## 6. Evidence-supported hypotheses

| Hypothesis | Prediction | Evidence | Test |
|---|---|---|---|
| **H1 data coverage** | training with gold-similar (hard) distractors and K up to 100 reduces F1 and F2 | F1 / F2 sit on item types absent from training (§3) | **N3** |
| **H2 GRPO signal** | GRPO on a hard-negative pool receives far more mixed groups than on the old pool, but may still saturate quickly | §3 | **N4-A** |
| **H3 label anchoring** | completing all-wrong groups with the gold decision recovers the 15% all-wrong signal. Expected to behave like SFT (it is a supervised signal) | §3 | N4-A variant |
| **H4 graded-reward risk** | partial credit for "related" wrong tools would reward exactly the F1 confusions (cosine about 0.7 to the gold), with no independent tool ontology to verify relatedness. **Expected harmful or neutral** | §1 | N4-B: only decision-type shaping |
| **H5 recency at large K** | randomised order at K up to 100 in training reduces the last-quarter attraction | §2 | N3 position evaluation |
