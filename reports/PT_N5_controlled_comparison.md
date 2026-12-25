# Paper 1 — N5: controlled comparison (pilot)

**Decision:** D-086.

**Status:** **incomplete.** Arms 1–5 were evaluated; arms 6–8 (GRPO from S-HN) did not run.

**Evaluation:** the sealed **N2 eval** (600 requests × 5 K, request-clustered CIs).

**Earlier benchmarks:** descriptive only; already analysed. Kimi is included only where items, candidate lists, prompts and scoring are identical (Paper 1 confirm hard; Baseline scale K = 50 / 100).

| # | Arm | Status | N2 eval joint | N2 eval tool items | N2 NO_CALL | Paper 1 confirm hard (300) | Baseline scale K = 50 / 100 |
|---|---|---|---:|---:|---:|---:|---|
| 1 | Frozen base 1.5B | measured | 50.8 | 63.2 | 13.7 | 56.7 | 53.7 / 52.0 |
| 2 | Conventional SFT (S-conv) | measured | 64.5 | **81.6** | 13.2 | **77.7** | **75.3 / 71.7** |
| 3 | Conventional GRPO (G-conv) | measured | 54.8 | 69.6 | 10.3 | 65.0 | 62.3 / 55.0 |
| 4 | Conventional SFT + GRPO | not re-evaluated (≈ SFT, D-082) | — | — | — | — | — |
| 5 | Hard-negative SFT (S-HN) | measured | **71.9** | 71.2 | **73.9** | 49.0 | 72.3 / 69.3 |
| 5b | Matched control SFT (S-ctrl) | measured | 61.1 | 74.9 | 19.7 | 66.0 | 69.7 / 66.3 |
| 5c | Curriculum SFT (S-HN-cur) | measured | 57.3 | 75.2 | 3.7 | 72.7 | 45.0 / 45.0 |
| 6 | S-HN + conventional GRPO | **not run (OOM)** | | | | | |
| 7 | Difficulty-aware GRPO (from base) | not planned this window | | | | | |
| 8 | S-HN + difficulty-aware GRPO (dynamic sampling / anchoring) | **not run (OOM)** | | | | | |
| 9 | Frozen Qwen2.5-7B | not evaluated on N2 eval (would need the shared service; not requested) | | | | 70.3 | 71.7 / 68.0 |
| 10 | Kimi K3.1 | no N2 eval predictions (no new Bedrock calls) | | | | **90.7** | **83.3 / 82.3** |

**Kimi gap on identical earlier items:**

| Benchmark | Best 1.5B | Kimi | Gap | Change vs before |
|---|---:|---:|---:|---|
| Paper 1 confirm hard | S-conv 77.7 | 90.7 | −13.0 pp | **not narrowed** (S-HN widens it to −41.7) |
| Baseline scale K = 100 | S-conv 71.7 | 82.3 | −10.6 pp | **not narrowed** |

**Compute:** each N3 SFT arm takes about 0.39 GPU-h (1,087–1,428 s). The window total was 5,729 s of shared-service downtime.
