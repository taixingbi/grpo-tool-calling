# Paper 1 — PT-R4: longer GRPO learning curve

**Decision:** D-078 (rule) / D-079.

**Status:** **the extension beyond 300 steps was NOT run.** Window R2 was cancelled by the research-priority update (frontier-model baseline first), so the rule pre-registered in `PT_R1_replication_protocol.md` §4 (resume 300 → 400; continue to 500 only if dev gains ≥ 0.5 pp and training is stable) was never applied.

This report contains only the existing measured curve (seed 42 to 300 steps, seeds 43 / 44 to 150).

## Measured curve (GRPO from base, Qwen2.5-1.5B, frozen recipe)

| Step | GPU-h (cumulative) | Dev joint, primary (s42 / s43 / s44) | Test joint, primary (s42; descriptive) | Zero-variance groups (s42 log, mean of the 10 steps ending there) |
|---:|---:|---|---:|---:|
| 0 (base) | 0 | 83.9 | 85.5 | — |
| 50 | 0.20 | 88.5 / 88.9 / 87.0 | 89.4 | 78% |
| 100 | 0.41 | 89.9 / 90.7 / 89.9 | 90.85 | 86% |
| 150 | 0.61 | 90.2 / 90.7 / 90.7 | 91.1 | 85% |
| 200 | 0.81 | 91.1 | 91.45 | 83% |
| 250 | 1.01 | 91.2 | 92.35 | 89% |
| 300 | 1.21 | 91.7 | 92.3 | 93% |

**Confirm:** GRPO at 300 steps scores 95.5 vs SFT 97.3 (3-seed mean).

**Probe of the training pool** (PT-R6):

| Checkpoint | Mixed (informative) groups |
|---|---:|
| Base | 39.5% |
| Step 50 | 22.3% |
| Step 150 | 11.9% |
| Step 300 | **7.6%** |

## Assessment (descriptive; no longer run made)

- **Dev curve:** still rising, but slowly: +0.0 to +0.5 pp per 50 steps after step 150.
- **Gap to SFT at 300 steps:** about 3.2 pp on dev (SFT seed-42 step 500: 94.9) and 1.8 pp on confirm.
- **Signal is running out:** by step 300 only about 0.6 informative groups per step remain, and 5.7% of pool prompts are never solved (zero advantage).
- **Extrapolation, a hypothesis and not a result:** under the frozen recipe the GRPO curve would need several hundred more steps (≥ 1–2 GPU-h) to approach SFT's dev level, and the remaining always-wrong prompts cannot be learned by this reward at all.

**Not run:** 300 → 400 → 500 (and 750 / 1,000). The window plan (`scripts/gpu/plans/pt_r2.plan`) and the rule script (`pt_r_ext_rule.py`) are committed for a later decision.
