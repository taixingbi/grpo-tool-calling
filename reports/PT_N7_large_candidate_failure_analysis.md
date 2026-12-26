# Paper 1 — N7-E: large candidate-set failure analysis (tool discrimination)

**Decision:** D-090.

**Code:** `paper1-post-training/eval/pt_n7e_large_k.py`.

**Results:** `results/PT_N7E_large_k.json`.

**Data:** N2 eval tool items (450 requests × K = 5, 10, 20, 50, 100), N7-B forced choice (NO_CALL impossible).

**Evidence labels:**
- **"Measured":** a within-K association. Factors co-vary, so these are associations, not causal effects.
- **"Hypothesis":** not tested here.

## 1. How much discrimination degrades (measured)

| Model | Forced choice K = 5 → 100 | Requests correct at K = 5 but wrong at K = 100 | Wrong at every K |
|---|---|---:|---:|
| Base | 80.7 → 52.4 | 32.4% | 9.1% |
| S-conv | 89.6 → 75.8 | 15.1% | 4.9% |
| S-HN | 89.8 → 72.9 | 18.9% | 5.3% |
| G-anchor | 89.8 → 73.8 | 18.4% | 5.1% |

**Reading:**
- **Most large-K errors are new errors on requests the model can solve at small K** (15–19%), not stable failures (5%).
- **Training slows degradation:** the base model loses 28 pp, trained models 14–17 pp.

**Error composition of the greedy router on tool items** (missed call / wrong tool, % of tool items):

| Model | K = 5 | K = 100 | Missed calls at K = 100 that forced choice gets right |
|---|---|---|---:|
| S-conv | 1.6 / 10.0 | 3.8 / 20.0 | 12% |
| S-HN | 12.4 / 7.8 | 21.8 / 14.0 | 42% |

**Reading:**
- **S-conv's large-K errors are almost all Decision 2.**
- **For S-HN, Decision 1 (missed calls) is the larger part.** 42–79% of its missed calls would have been correct choices.

## 2. Candidate factors (within-K tercile contrasts; S-conv forced choice, low → high tercile)

| Factor | K = 20 | K = 50 | K = 100 | Status |
|---|---|---|---|---|
| **Distractor density** (# distractors with cosine ≥ 0.70 to the gold) | 92 → 82 → 74 | 89 → 76 → 68 | **86 → 77 → 65** | **Measured; the strongest and most consistent association (all models)** |
| Prompt length (context) | 82 → 82 → 84 | 79 → 77 → 77 | 81 → 77 → 69 | **Measured only at K = 100 (> 2.1k tokens)**; confounded with distractor count and description length |
| Gold position (first / middle / last third) | 84 / 81 / 82 | 79 / 78 / 76 | 77 / 75 / 75 | No consistent effect for trained models; Base shows primacy at K = 100 (65 / 48 / 45) |
| Gold description length | 79 → 81 → 87 | 77 → 78 → 78 | 74 → 72 → 80 | Weak; short descriptions are slightly harder |
| Gold seen in training (yes / no) | 81 / 87 | 75 / 83 | 72 / 84 | Measured: **seen golds are harder**, so insufficient training coverage is *not* supported (seen tools have denser neighbourhoods; plausible confound) |
| Ambiguity flag (yes / no) | 68 / 87 | 64 / 81 | 61 / 80 | Measured: flagged items (distractor cosine 0.80–0.88) lose about 19 pp; label ambiguity is a likely contributor (labels not verified) |
| Track (seen / unseen tool / held-out family) | 83 / 87 / 79 | 79 / 83 / 70 | 74 / 84 / 69 | The held-out family is hardest; unseen tools are easier (lower density) |

**Density vs K:**
- **Low-density items at K = 100** (86%) score below **low-density items at K = 20** (92%).
- **So about 6 pp of degradation remains** after holding density roughly constant: a K-specific residual from list length, context or position. This is measured, not decomposed further.

## 3. What the wrong picks look like (measured; S-conv, forced choice)

| K | Wrong picks | Chosen = most gold-similar distractor | Chosen in top 5 by similarity | Chosen more lexically similar to the request than the gold | Chosen description longer | Chosen is a trained name |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 47 | 30% | 100% | 60% | 47% | 81% |
| 20 | 78 | 18% | 47% | 53% | 45% | 65% |
| 100 | 109 | 14% | 31% | 36% | 38% | 71% |

**Reading:**
- **Errors become diffuse at large K.** Only 31% fall among the 5 most gold-similar distractors.
- **No single shortcut explains them.** Lexical attraction (36%), length preference (38%) and position (24–28% per quarter) are each near chance.
- **A mild pull towards trained tool names** may exist: 71% of wrong picks vs about 70% of the registry, so this is not significant.

## 4. Kimi K3.1 on identical items (existing predictions; Baseline scale K = 50 / 100; greedy, no forced choice)

| Model | Wrong tool K = 50 / 100 | Chosen = most gold-similar | Chosen in top 3 | Mean gold–chosen cosine |
|---|---|---|---|---|
| Kimi K3.1 | 27 / 30 | 30% / 30% | **59% / 43%** | 0.77 / 0.76 |
| S-conv | 49 / 58 | 25% / 22% | 43% / 45% | 0.75 / 0.75 |
| S-HN | 33 / 43 | 18% / 16% | 61% / 47% | 0.76 / 0.74 |

**Reading:**
- **Kimi makes about half as many wrong-tool errors** as S-conv (its discrimination advantage: +13.1 pp, N7-A).
- **Its remaining errors** concentrate somewhat more on genuinely similar tools.

## 5. Causes of the K = 50 / 100 gap

| Candidate cause | Evidence | Verdict |
|---|---|---|
| Semantic discrimination limits (near-duplicate distractors) | the density effect at every K and in every model; flagged items −19 pp | **Measured, main association** |
| Distractor density (more near-duplicates as K grows) | near distractors grow with K; the density tercile explains most of the within-K variance | **Measured** |
| Context length | only at K = 100, above about 2.1k tokens; confounded | **Partial / uncertain** |
| Candidate ordering | no consistent position effect in trained models | **Not supported** (base model only) |
| Insufficient training coverage | seen golds are *harder* than unseen | **Not supported** |
| Ambiguous tool descriptions / labels | flagged −19 pp; unverified labels | **Plausible contributor (hypothesis: label noise vs true confusability not separable without annotation)** |

**Implication:** an objective that explicitly separates near-duplicate tools inside large lists targets the measured bottleneck (Hypotheses B / D, PT_N8_method_proposal.md). Its novelty is moderate (PT_N8_research_gap_review.md), and it is not authorised.

**Figure:** `reports/figures/pt_n7b_large_k_failure.svg`; `pt_n7b_forced_choice_vs_k.svg`.
