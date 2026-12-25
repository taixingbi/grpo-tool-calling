# Paper 1 — N6: conditional follow-up plan

**Decision:** D-086.

**Status:** **proposal only; not launched.** Each step requires explicit approval.

## Step 1: complete the registered N4 pilot (minimum next experiment)

| Item | Plan |
|---|---|
| Arms | G-uni, G-dyn (oversample 2), G-anchor, all from the frozen merged S-HN step-248 checkpoint and the same pool (`grpo_pool_hn`) |
| Changes (operational only) | `gen_chunk: 16`; `PYTORCH_ALLOC_CONF=expandable_segments:True`; extra logging (all-correct / all-wrong / mixed groups, ≥ 1 correct sample) |
| Budget | 75 steps or 30 min each (as registered); dev selection at 25 / 50 / 75 |
| Evaluation | dev; then the sealed N2 eval **once** (registered for these arms) plus the earlier identical items (Paper 1 confirm hard, Baseline scale K = 50 / 100) |
| Window | about 2.0 h (3 × 33 min training + about 25 min evaluation + overhead); shared-service downtime about 2.1 h |

## Step 2: controls needed before any GRPO claim (only if Step 1 shows a gain over S-HN)

1. **Supervision-matched control for anchoring:** SFT from S-HN on exactly the (prompt, gold) pairs that anchoring injected, at the same count and number of updates. This separates RL from added supervision.
2. **Compute-matched comparisons:**
   - G-dyn generates 2× rollouts per step, so report it at matched rollouts as well as matched optimizer steps;
   - compare SFT-continued-training for the same GPU minutes.
3. **Calibration control for the NO_CALL shift:** S-ctrl with a dev-fitted P(call) threshold. This tests whether S-HN's gain is "just" a threshold change.

## Step 3: replication and confirmation (only if Steps 1–2 pass the gates)

**Replication:** 3 seeds of the best GRPO arm and of S-HN.
- **Cost estimate:** about 3 × (0.4 h SFT + 0.6 h GRPO) ≈ 3 GPU-h + evaluation.
- **Power:** with 600 requests (about 450 tool items per K) and request-clustered CIs of about ±2.5–3.5 pp in the pilot, a 3 pp gate is at the edge of detectability; seed averaging narrows the item-level CI only modestly.

**A fresh confirmation set (N2-confirm2):** the current sealed N2 eval must not be used for method development. A new split is required.
- **Sources:** about 600 further requests are available (unused eligible rows: about 2,000 unseen-tool and 2,500 seen; families limited to about 500).
- **Construction:** the same builder, a different seed and disjoint pids.

## Step 4: second model family

Only if the result is positive and replicated (Granite 3.1 2B is prepared, D-078).

## Remaining methodological novelty (honest assessment)

**What is not novel:** every component is known: dynamic sampling, budget reallocation, off-policy anchoring, curricula, hard negatives.

**Possible contributions** (if supported):
- (a) a controlled demonstration, specific to routing, of *which* published fix helps when the bottleneck is semantic near-miss selection among many tools;
- (b) the abstention / missed-call trade-off induced by plausible-distractor training, and its interaction with RL.

**Neither is established yet.**
