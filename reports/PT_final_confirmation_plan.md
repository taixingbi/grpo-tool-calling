# Paper 1 — Final confirmation plan (confirm2): APPROVED AND EXECUTED (D-095; results in PT_final_confirmation_results.md)

**Decision:** D-094.

**Status (D-095):** approved by the user and **executed once** after the freeze (`results/PT_confirm2_freeze.json`).
- Results: [PT_final_confirmation_results.md](PT_final_confirmation_results.md).
- **The Kimi cost estimate below ($13–15) was wrong.** The dry run gave $25.73; the user approved a $30 cap, and the actual estimate was $21.01.
- The text below is the plan as written before execution.

## Set

| | |
|---|---|
| File | `data/processed/pt/n8/confirm2.jsonl` (sha256 in `data/manifests/derived/pt_n8.json`) |
| Requests | 610 (305 tool / 305 NO_CALL) × K = 5, 10, 20, 50, 100 = 3,050 items |
| Registered exclusion | p034485 (TF-IDF 0.842 to an N2 `train_hn` request; `results/PT_N9_confirm2_exclusions.json`) |
| **Eligible** | **609 requests, 3,045 items** for a common comparison of every registered method |
| Held-out-family track | 8 requests (40 items). Contaminated for PT-era models (original SFT / GRPO, seeds, SFT → GRPO, filtered and extended GRPO, the Baseline-trained supervised LR): their training contains those tools. Valid only for N2-trained arms. Descriptive only (8 requests). |
| Unseen tools | 795 unseen-track items. No unseen gold appears in any training candidate list (UTRB contamination audit). |

## Preconditions (all required before approval is requested)

1. The UTRB-v1 comparison is complete for every available method (D-094).
2. A **freeze** file records:
   - the method list and checkpoint hashes;
   - protocols (joint routing, forced choice, calibrated routing);
   - prompts (R_name);
   - decoding settings;
   - calibration thresholds, already fitted on N2 dev and copied, never refit;
   - the combined-router pairs;
   - the analysis code sha256 and the primary contrasts.
   It must be written **before** any confirm2 output exists.
3. **No method may be added after the freeze.** N9 is excluded unless it is trained, evaluated on UTRB-v1 and frozen beforehand.

## Registered primary analysis (proposed; to be frozen)

**Primary metric:** joint routing accuracy on the 3,045 eligible items, with request-clustered paired bootstrap.

**Primary contrasts:**
1. Original SFT vs base 1.5B.
2. Hard-negative SFT, calibrated, vs original SFT, calibrated.
3. Best GRPO variant vs its SFT start.
4. Original SFT vs Qwen 7B.
5. Original SFT vs Kimi K3.1.

**Multiplicity:** Holm across the five contrasts.

**Secondary:**
- forced choice (local models only);
- by K;
- NO_CALL;
- unseen tools;
- per-track results (the held-out-family track descriptive only).

## Execution estimate

| Item | Requests | Where | Estimate |
|---|---:|---|---|
| Local checkpoints (≈ 17 adapters / merged models, joint + forced) | ≈ 17 × (3,050 + 1,525) ≈ 78k | gpu-node-1, one or two windows | ≈ 30 min per ~40k requests at the D-094 rate. Likely two windows of < 45 min each (each ≤ 60 min) |
| Qwen 7B (shared service) | 4,575 | shared vLLM, conservative concurrency | ≈ 10–15 min, no downtime |
| Kimi K3.1 (joint only) | 3,050 | Bedrock | ≈ $13–15 estimated: NO_CALL-heavy (50%) and a mean K of 37, so per-item cost is lower than on UTRB-v1. Proxy pricing, not billing; needs a budget approval |
| CPU routers | 3,050 each | workstation | minutes; no approval beyond the plan |

## Stop rules

- **No mid-run inspection:** outputs are written under `sealed/` with their sha256 and analysed only after every planned output exists.
- **No reruns after inspection:** a failed run is re-executed only for missing items, with the same configuration.
- **Exclusion stays fixed:** p034485 stays excluded in the primary analysis. A sensitivity analysis with all 610 requests is reported.
