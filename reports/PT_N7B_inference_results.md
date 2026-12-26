# Paper 1 — N7-B: inference window results (execution record)

**Decision:** D-090 (the user approved the prepared window).

**Scope:** inference only on gpu-node-1. There was no training and no parameter update, and gpu-node-2 was not contacted.

**Manifest:** `data/manifests/derived/pt_n7b.json`.

**Outputs:** `results/pt_runs/n7b/` (gitignored; eval files sealed and registered in `sealed/SEALED.json`).

## Execution

| Item | Value |
|---|---|
| Window | 02:19:36 → 02:48:01 UTC (driver wall time 1,695 s) |
| **Shared 7B downtime** | **1,692 s (28.2 min)**; target 38–46 min, hard stop 58 min (watchdog) |
| Serving | phase 1: base + S-conv, S-ctrl, S-HN (hn248), S-HN-cur (cur186) adapters (946 s); phase 2: merged S-HN start + G-uni, G-dyn, G-anchor (713 s) |
| GPU (RTX 3090) | peak 21,955 MiB; max 77 °C; mean utilisation 95–96% |
| Throughput | 20–25.5 rows/s per model (forced choice); median request latency about 2 s at 48-way concurrency |
| Rows written | about 42.6k requests: M0 540 greedy + 10 log-prob checks; Tier 1 26,730 forced choices (9 models × 2,970 tool items, dev + eval); Tier 2 7,680 dev rows × 2 requests (8 models) |
| Failures | none (all jobs rc 0) |
| Restoration | by the close script and independently: health 200, `/v1/models` = Qwen/Qwen2.5-7B-Instruct, chat "OK", GPU 20.2 GB, the original vLLM process running |

## Integrity checks

- **Checkpoints:** all 9 sha256 values verified on the node before the window against the serve-time records (`results/pt_runs/n4*/serve_*.adapters_sha256`) and `pt_n4g.json`.
- **Inputs:** dataset hashes match `pt_n2.json` (candidate order is part of the hashed file). The 30 stored prediction files match their freeze records.
- **Reproducibility (M0):** greedy re-runs of 60 dev items × 9 models reproduce the stored predictions on **538 / 540** items. The first-token p_call differs by ≤ 0.048.
- **Forced choice (Tier 1):** decoding is constrained to the candidate names. **NO_CALL never appeared.**
  - **Invalid outputs:** 1 dev item (`n2.dev.seen_tool.p054011.k100`) was invalid for 6 of 9 models, and 1 eval item for Base only. Both are counted as wrong.
  - **Likely cause:** candidate names that are prefixes of other names (e.g. `check_email` / `check_email_domain`). The raw text of constrained outputs was not stored, so this is unconfirmed.

## Registered log-prob semantics check (PT_N7B §3)

| Model | Unconstrained log-prob of the greedy name | The same name as a single constrained choice |
|---|---|---|
| hn248 (5 items) | −0.014 to −0.078 | −0.0002 to −0.002 |

**Verdict:**
- **Finding:** vLLM returns **post-constraint** (renormalised) log-probs, and S-conv's near-zero log-probs made its automatic verdict look "raw".
- **Consequence (pre-registered):** the sequence-level call scores **S2 / S3 cannot be computed**, because a single-choice `NO_CALL` request always scores about 0.
- **Handling:**
  - **Score used:** all score-based analyses use the stored first-token score S1, as the protocol prescribes for this case.
  - **No new scores:** no alternative scoring method was introduced after seeing results.
- **Tier 2:** it ran as queued (stopping it would have aborted phase 2). Its forced choices on dev NO_CALL items are not used, because any call on a NO_CALL item is an unnecessary call whichever tool it names.
- **Forced log-probs:** they are kept as within-candidate normalised scores only.

## Not run

- **Tier 2 on eval:** needs separate approval, and is moot because the scores are invalid.
- **Other:** no additional scoring or windows.
