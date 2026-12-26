# Paper 1 — N7-D: decoupled-learning proposal and fresh confirmation protocol

> **Status note (2026-12-26):** Superseded by D-091: N7-B criterion R3 failed, so Methods A–C are NOT pursued (decision-decoupling line closed, NO-GO). The fresh-confirmation design in §5 was implemented as N2-confirm2 (PT_N8_confirmation_dataset_audit.md). Kept unchanged below as the historical record.

**Decision:** D-089.

**Status:** **PROPOSAL ONLY.** Nothing here is implemented or trained.

**Gating:**
- **Before any method work:** Methods A–C are designed only to the extent the diagnostic evidence supports them.
- **Trigger:** none is run unless N7-B criterion **R3** passes, and only after approval.

**Architecture sketch:** `reports/figures/pt_n7_decoupled_architecture.svg`.

## 1. What the evidence supports

| Finding (N7-A) | Consequence for method design |
|---|---|
| GRPO gains = calibration (downward-exact) | Any RL / threshold-moving method must beat **Method D** at matched call rate, or it is not a contribution |
| Hard-negative SFT improves the call ranking (AUROC +0.26 vs control) but **not** discrimination vs S-conv | A good Decision-1 signal can be trained, and it is separable from Decision 2 |
| No arm beats S-conv on discrimination; the Kimi gap is mostly discrimination (+8 to +13 pp) | The unsolved part is **Decision 2 at large K**; a decoupled method must improve it, not only re-balance calls |
| Two-stage composite of existing models: +1.6 pp over S-HN (exploratory) | Small headroom from combining detector and selector; mostly an operating-point effect |

**Implication:** Methods A–C are justified **only** as ways to (i) keep S-HN-quality call detection while (ii) training Decision 2 on its own signal. If N7-B shows R1 (upward calibration explains S-HN) and no R3 headroom, the research direction is **NO-GO**.

## 2. Methods (proposals)

| Method | Design | Training signals | Key risk |
|---|---|---|---|
| **D: calibration only (mandatory baseline)** | any single model; call iff s ≥ τ (τ on dev, global and per K) | none | none; it is the bar |
| **A: two-stage routing** | (1) a call / no-call classifier: S-HN's score, or a LoRA classifier trained on call labels (hard negatives included); (2) a tool selector trained on **tool items only**, with forced-choice loss over the K names | Stage 1: binary call label; Stage 2: cross-entropy over the gold name among K candidates (hard-negative candidate sets) | 2× inference; error compounding; selector never sees NO_CALL |
| **B: shared backbone, two heads / objectives** | one LoRA model; L = L_call (binary, first-token `NO_CALL` vs call mass) + λ · L_select (cross-entropy over candidate names on tool items only) | separate losses; λ tuned on dev | the heads compete through the shared backbone; λ is a new hyperparameter |
| **C: decoupled post-training** | start from S-HN; Stage 1 freezes the Decision-1 behaviour (KL to S-HN on the first token); Stage 2 trains Decision 2 with forced-choice SFT or GRPO **on tool items only**, with a reward for the correct tool and no reward for calling | Decision 1: KL anchor; Decision 2: tool-only reward | RL on tool-only prompts may still shift the call threshold, so the threshold is measured and re-calibrated (Method D on top) |

**Controls for every method:**
- **Baselines:** S-conv + D, S-HN + D, G-uni + D, plus the N7-A composite (S-HN detector + S-conv selector + D).
- **Matching:** the same data (N2 train requests, hard-negative candidate sets), the same number of optimizer steps, and matched GPU time (report GPU-min). Method A counts both stages.
- **Comparison:** at **matched call rate** (several dev-fixed rates) and with forced-choice accuracy (PT_N7B §4).

## 3. Pre-registered success criteria (for a later approval)

1. **Primary:**
   - **Measure:** at the dev-optimal operating point, joint accuracy Δ vs the **best calibrated baseline** (D applied to each baseline; the best on dev).
   - **Criterion:** Δ ≥ +2 pp, CI > 0, on the fresh confirmation set.
2. **Decision 2:** forced-choice accuracy Δ ≥ +2 pp vs S-conv, CI > 0, pooled over K = 50 + 100.
3. **No-degradation:** NO_CALL accuracy at matched call rate, lower bound > −1 pp; unseen-family forced-choice Δ ≥ 0, lower bound > −2 pp.
4. **Replication:** 3 seeds before any claim.

## 4. Compute (estimate; only after approval)

| Method | GPU time |
|---|---|
| A | stage 2 about 0.4 GPU-h (SFT on 3,000 tool items, 250 steps) + stage 1 about 0.3 GPU-h if retrained |
| B | about 0.45 GPU-h |
| C | about 0.5 GPU-h |

Evaluation is about 40 min per window (N7-B style). For 3 seeds × 3 methods, about 5 GPU-h of training plus 2 evaluation windows.

## 5. Fresh confirmation protocol (N2-confirm2): design, not built

| Requirement | Design |
|---|---|
| **No request or template leakage** | new pids disjoint from all N2 splits, Paper 1 splits and the Baseline scale set; skeleton and near-duplicate filters of `pt_n2_audit.py` (Jaccard / MinHash on normalised requests) against **all** earlier items |
| **Strict held-out tools and families** | a new k-means family split (seed ≠ 85001) **at the name level**; held-out names absent from every training set ever used (N2, original Paper 1 SFT / GRPO) |
| **Balance** | 50% tool / 50% NO_CALL at every K (N2 eval was 75 / 25), so Decision 1 is measured with equal weight |
| **Semantically similar but functionally distinct distractors** | the N2 rule: semantic + lexical + random distractors, cosine to gold < 0.88; NO_CALL candidate sets built from near-miss tools of the request's nearest family |
| **K = 5, 10, 20, 50, 100** | every request at all five K, nested candidate sets |
| **Explicit ambiguity flags** | flag = any distractor at cosine 0.80–0.88 to the gold, or a BM25 top-1 distractor; flagged items stay in and are analysed separately; no relabelling; **no human annotation** |
| **Size** | about 600 requests × 5 K (3,000 items); about 2,000 unseen-tool and 2,500 seen eligible rows remain; families limited to about 500 |
| **Frozen before evaluation** | metrics (PT_N7A §1 denominators), matched-call-rate procedure, criteria (§3), analysis code hash, and dev-fitted thresholds recorded in a freeze file **before** any model sees the set |
| **Single use** | evaluated once per registered method cycle; never used for selection |

**Status of the current N2 eval:** inspected. It is **not** used for any confirmatory claim.
