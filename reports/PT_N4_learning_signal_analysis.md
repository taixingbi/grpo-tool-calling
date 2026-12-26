# Paper 1 — N4: GRPO learning-signal analysis

**Decision:** D-087.

**Sources:** the train logs of window n4g (`results/PT_N4G_comparison.json` → `training`).

**Logging (added in D-087; no effect on training):** per step, group types (all-correct / all-wrong / mixed) for drawn, pre-anchor and trained groups, by prompt label; non-zero advantages; within-group reward variance; signal per GPU-minute; and the NO_CALL rate on tool prompts.

## Group types over the whole run

| | uni (74 steps) | dyn (59 steps) | anchor (74 steps) |
|---|---|---|---|
| Drawn groups: all-correct / all-wrong / mixed | 225 / 56 / 311 | 370 / 75 / 499 (16 per step) | 211 / 56 / 325 |
| Drawn mixed ratio | 52.5% | 52.9% | 54.9% |
| Trained groups: all-correct / all-wrong / mixed | 225 / 56 / 311 | 34 / 9 / 429 | 211 / **0** / 381 (56 anchored) |
| **Trained mixed ratio** | **52.5%** | **90.9%** | **64.4%** |
| Tool prompts, drawn: all-correct / all-wrong / mixed | 106 / 48 / 184 | 171 / 60 / 295 | 101 / 47 / 190 |
| No-call prompts, drawn: all-correct / all-wrong / mixed | 119 / 8 / 127 | 199 / 15 / 204 | 110 / 9 / 135 |
| Non-zero advantages per step (of 64) | 33.6 | 58.2 | 41.2 |
| Within-group reward variance (mean) | 0.088 | 0.155 | 0.101 |
| **Mixed groups trained per GPU-minute** | 10.3 | **14.2** | 12.6 |
| Non-zero advantages per GPU-minute | 82.7 | **113.3** | 101.1 |
| Rollouts generated per GPU-minute | 157 | 249 | 157 |

**What this shows:**
- **The hard-negative pool fixes the old signal problem.** About 53% of drawn groups are mixed, against about 11% (0.9 of 8) on the original pool after SFT (PT-R6). All-wrong groups are rare (9.5%) and are mostly tool prompts.
- **Dynamic sampling** raises the trained mixed ratio to 91% and the useful signal per GPU-minute by 37%, at 2× rollouts per step (59 steps instead of 74 in the 30-minute budget).
- **Anchoring** touches only 56 groups (9.5%): 56 gold demonstrations in total, of which 47 are tool prompts.

## Trajectories (first 10 → last 10 steps)

| | uni | dyn | anchor |
|---|---|---|---|
| Reward, all prompts | 0.650 → 0.672 | 0.609 → 0.669 | 0.664 → 0.680 |
| Reward, tool prompts | 0.540 → 0.654 | 0.629 → 0.627 | 0.561 → 0.677 |
| Reward, NO_CALL prompts | 0.806 → **0.744** | 0.625 → 0.733 | 0.806 → **0.710** |
| NO_CALL output rate on tool prompts (missed-call tendency) | 0.316 → 0.234 | 0.256 → 0.230 | 0.303 → 0.221 |
| Entropy estimate (nats per token) | 0.356 → 0.188 | 0.359 → 0.315 | 0.372 → 0.198 |
| KL per token (last 10 steps) | 0.0110 | 0.0170 | 0.0048 |
| Minimum valid-output rate | 87.5% | 81.3% | 89.1% |

**Figures:** `reports/figures/pt_n4g_signal.svg` (mixed groups per step), `pt_n4g_reward.svg` (reward by prompt label), `pt_n4g_dev_vs_gpu_time.svg` (dev accuracy vs GRPO GPU-minutes).

## Learning mechanism (the D-086 failure mechanism)

**What GRPO learned: the call threshold.**
- **The pressure is towards calling.** The reward pays correct tool calls and correct NO_CALL equally. Tool prompts are 56% of the pool and supply more of the mixed groups (59% for uni). The missed-call tendency on tool prompts falls (32% → 23%), while reward on NO_CALL prompts falls (0.81 → 0.71–0.74).
- **The eval effect matches.** Missed calls drop by 6 pp and unnecessary calls rise by 8 pp. On tool items where both the start and the GRPO model call a tool, selection accuracy does not change (+0.1 to +0.3 pp, CIs include 0; post-hoc).
- **The policy oscillates, it does not improve.** On dev, tool and NO_CALL accuracy move in opposite directions between checkpoints (for example, uni: step 25 tool 74.4 / NO_CALL 66.7; step 50 tool 70.6 / NO_CALL 74.2). Joint dev accuracy stays within 71.5–72.8.

**Did better signal use translate into better accuracy? No.**
- **Dynamic sampling vs uniform:** the most signal per GPU-minute, but the same joint accuracy (−0.1 [−0.8, +0.6]). It moves less along the trade-off (tool −1.2 [−2.0, −0.5], NO_CALL +3.3 [+1.9, +4.9]), plausibly because it took fewer steps in the same budget.
- **Anchoring vs uniform:** identical within ±0.4 pp on every track (all +0.0 [−0.3, +0.4]; tool +0.1; NO_CALL −0.1). The rare all-wrong groups carry too little weight to matter here.

**Anchoring caveat:** any anchoring gain would be injected supervision.
- **Proposed control** (not launched): SFT from the same start on exactly the 56 anchored (prompt, gold) pairs at the same step positions, with uniform GRPO otherwise.
- **Priority:** low, because anchoring shows no effect to explain.

## Limitations

- **One seed per arm.**
- **Budget asymmetry:** the dyn arm completed fewer optimizer steps (59 vs 74) within the same time.
- **Selection:** dev selection picked early checkpoints (step 25) for uni and anchor.
- **Group types:** computed from 0/1 rewards; "mixed" means at least one correct and at least one wrong rollout among 8.
