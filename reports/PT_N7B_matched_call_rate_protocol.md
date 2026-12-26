# Paper 1 — N7-B: matched-call-rate inference protocol

> **Status note (2026-12-26):** Executed in D-090 (PT_N7B_inference_results.md, PT_N7_matched_call_rate_analysis.md). The sequence-level scores S2 / S3 proved invalid (post-constraint log-probs; §3 handling applied). The protocol text below is unchanged.

**Decision:** D-089.

**Status:** **PREPARED, NOT LAUNCHED.**
- **Node contact:** none. GPU execution needs explicit approval.
- **Scope:** inference only; no training.

**Prepared artifacts:**

| Artifact | Purpose |
|---|---|
| `scripts/gpu/plans/pt_n7b.plan` | window plan |
| `scripts/gpu/plans/pt_n7b_jobs.txt` | workstation jobs |
| `pt_eval.py --forced-only [--only-label tool] [--nocall-seq]` | the new mode; tested against a stub server (`tests/test_pt_n7.py`) |

## 1. Question

N7-A settled the downward direction exactly on CPU:
- **GRPO:** reproduced by calibrating the S-HN start.
- **S-conv / S-ctrl:** calibrated down, they fall short of S-HN.

**Open (upward direction):**
- **H-up:** *if S-HN called as often as S-conv, would its correct-tool accuracy match S-conv's? Does any model's call decision and tool choice combine better than another's at the same call rate?*
- **Why inference is needed:** this requires the tool each model would choose on items where it did **not** call. The greedy outputs do not contain it.

## 2. Measurements per model and item (all frozen checkpoints; nothing retrained)

| ID | Request | Output | Items |
|---|---|---|---|
| M1 | decoding constrained to the K candidate names (vLLM `structured_outputs.choice`) | **forced tool** + its sequence log-prob and token count | Tier 1: all **tool** items, dev (720) + eval (2,250) |
| M2 | the same constrained request on NO_CALL items + a constrained request for the single sequence `NO_CALL` | log p(best tool sequence), log p(`NO_CALL` sequence) | Tier 2: all **dev** items (960); eval optional |
| M0 | greedy re-run on 60 dev items | must reproduce the stored predictions | each serving phase |
| (stored) | first-token p_call / p_nc | already on disk for every item and model | — |

**Models (8):**
- **Phase 1** (base model + 3 adapters): Base, S-conv, S-ctrl, S-HN (hn248).
- **Phase 2** (merged S-HN start + 3 adapters): start, G-uni (step 25), G-dyn (step 50), G-anchor (step 25).
- **Optional:** G-conv and S-HN-cur, a third phase at +6 min.

## 3. Call scores and their pitfalls

| Score | Definition | Issue | Handling |
|---|---|---|---|
| S1 first-token margin (stored) | log p_call − log p_nc over the first token | top-20 truncation; prefixes shared between names and `NO_CALL`; ignores later tokens | the reference score; already exact for downward analyses |
| S2 sequence margin | log p(forced tool sequence) − log p(`NO_CALL` sequence) | multi-token names: longer names get lower log-probs (length bias); greedy-constrained decoding gives the best greedy path, not the max over candidates | report raw and per-token-normalised variants; length bias checked by regressing S2 on the token count on dev |
| S3 normalised candidate score | softmax over {forced tool, `NO_CALL`} sequence log-probs | the same length bias; does not use the K − 1 other names | its calibration is checked on dev only |

**Candidate-set size:**
- **Effect on S1:** p_call sums over more first tokens as K grows, so S1 drifts upward with K.
- **Remedy:** all thresholds are fitted **per K on dev** as well as globally, and both are reported.

**Tokenisation:**
- **Model family:** all eight models share the Qwen2.5 tokenizer, so scores are comparable across arms. They are **not** comparable with Kimi, which is excluded from score-based analyses.

**Logprob semantics:**
- **Risk:** vLLM may return logprobs from the raw model distribution or after the constraint mask.
- **Check:** the M0 smoke step checks this on a 5-item sample (the constrained-request log-prob of an unconstrained greedy output must equal its unconstrained log-prob). The report states which one was used.

## 4. Analyses (thresholds from dev only; eval used once per analysis)

1. **Forced-choice tool discrimination:** accuracy of M1 on **all** tool items. This is the selection-bias-free Decision-2 measure, which N7-A could not give. Paired, request-clustered CIs; by K, track, semantic / lexical hardness and flags.
2. **Matched call rates, both directions:**
   - **Decision rule:** call iff score ≥ τ; tool = M1 forced choice.
   - **Matching:** τ is fitted on dev to a target call rate (each reference model's greedy call rate, plus a grid of 50–95%) and applied to eval.
   - **Reported at each matched rate:** joint, correct-tool and NO_CALL accuracy, and paired Δ.
3. **Precision–recall curves of Decision 1:** tool vs NO_CALL by score; AUROC and AUPRC per K.
4. **Risk–coverage:**
   - **Coverage:** call rate.
   - **Selective risk:** (wrong tool + unnecessary call) / calls.
   - **Summary:** AURC with clustered CIs.
5. **Tool-selection accuracy at matched operating points:** correct_tool / calls at equal coverage.
6. **Calibration-only baseline (Method D):** every arm's best dev-fitted τ, the mandatory comparator for any future training method.

## 5. Forced choice is a different task

| | Joint routing (original) | Forced choice (M1) |
|---|---|---|
| Output space | K tools + `NO_CALL` | K tools |
| Items | tool and NO_CALL | **tool items only** (gold verified by the dataset rules; flagged items reported separately) |
| Measures | both decisions together | Decision 2 alone |
| Behaviour | the model's own operating point | **not** what the deployed model does; an upper bound on selection quality given a perfect call decision |

**Use of forced-choice accuracy:**
- **Not comparable with joint accuracy:** it is never compared directly with joint accuracy or with Kimi's joint numbers.
- **Where it is used:** only inside the matched-call-rate composition and as the Decision-2 metric.

## 6. Pre-registered decision criteria (fixed before running)

**R1. Upward calibration explains S-HN.**
- **Test:** S-HN at S-conv's dev-matched call rate, Δ correct-tool vs S-conv.
- **Criterion:** within ±1.5 pp, and NO_CALL accuracy ≥ S-conv's.
- **If met:** S-HN is simply the better call detector on the same selector.

**R2. Discrimination differs across arms.**
- **Test:** forced-choice accuracy, S-HN − S-conv and G-uni − start.
- **Criterion:** a paired CI that excludes 0.
- **If not met:** no arm improves Decision 2 over S-conv.

**R3. Decoupling headroom.**
- **Test:** the best detector (by dev AUROC) combined with the best forced-choice selector, at the dev-optimal τ, vs the best single model at its dev-optimal τ.
- **Criterion:** Δ joint ≥ +2 pp with CI > 0 on eval.
- **If met:** headroom exists beyond calibration. A GO for N7-D Methods A–C becomes possible, still to be confirmed on the fresh set (§8 of PT_N7D).

**R4. K-dependence.** Forced-choice accuracy and call AUROC are reported per K; descriptive only.

## 7. Compute estimate (gpu-node-1, RTX 3090, vLLM 0.17.1)

**Throughput from earlier windows:**
- **n4g dev / eval greedy evaluation:** 20–26 rows/s with 3–10 LoRA adapters.
- **Constrained decoding:** assumed 15–20 rows/s (xgrammar choice lists of up to 100 names).
- **`NO_CALL` request:** prefix-cache hits, about 2× faster.

**Request counts and time:**

| Part | Requests | Time |
|---|---:|---|
| M0 reproducibility | 8 × 60 = 480 | < 1 min |
| Tier 1 (M1, dev + eval tool items) | 8 × 2,970 = 23,760 | **20–26 min** |
| Tier 2 (M2, dev) | 8 × 960 × 2 = 15,360 | **8–11 min** |
| Serving start-ups (2 phases) | — | about 6 min |
| Window open / close | — | about 2 min |
| **Total shared-7B downtime (recommended Tier 1 + Tier 2-dev)** | — | **about 38–46 min** |

**Memory:**
- **Serving:** vLLM at `--gpu-memory-utilization 0.85` peaked at 21.9 GB in n4g. Three adapters per phase fit within `--max-loras 4`.
- **Training:** none.

**Optional Tier 2 on eval:** 8 × 3,000 × 2 = 48,000 requests, +35–45 min. Needs separate approval. It is required only if S2 / S3 outperform S1 on dev.

**Safeguards:**
- **Priority order:** M0 → Tier 1 → Tier 2.
- **Watchdog:** 75 min.
- **Restore:** the EXIT trap restores and verifies the 7B service (health, model list, test inference).
- **gpu-node-2:** never contacted.

## 8. What N7-B cannot answer

- **Training-time effects:** it does not test whether a *trained* decoupled model beats calibrated baselines (N7-D, fresh set).
- **Confirmation:** the N2 eval has been inspected. N7-B results on it are diagnostic; any method claim needs the fresh confirmation set (PT_N7D §8).
