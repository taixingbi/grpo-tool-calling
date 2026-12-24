# P4-E — Execution-grounded GRPO (P4E-D)

**Scope.**
- Two GRPO pilots, both with reward R4 (`reports/P4E_reward_calibration.md`). Rules pre-registered in D-052 and D-053; the outcome is in D-055 and D-056.
- Selection used dev only. Confirmatory-set and capability results are in `reports/P4E_final_comparison.md` and `reports/P4E_capability_drift.md`.

## Setup

- **Model and adapter:** Qwen2.5-1.5B starting checkpoint, LoRA r16 (α 32, all projection layers), `configs/p4e_grpo.yaml`.
- **Rollouts:** genuine multi-turn rollouts in the sandboxed Phase 3 environment, from the P4 training pool (`data/processed/p4/grpo_pool.jsonl`, train worlds only).
  - G = 8 and 4 tasks per step, so 32 episodes per step.
  - Limits: 8 turns, 10 tool calls, 384 new tokens per turn.
- **Loss:** policy-token mask (tool outputs and prompts are not trained), clipped surrogate, k3 KL to the starting checkpoint (β 0.04), centred advantages.
- **Curriculum:** 4 stages. Stage 2 is C1/C2/C3, stage 3 is G1/G6/G2/G5, and stage 4 mixes the target families with no-tool and clarification tasks.
- **Rules (D-052):**
  - Smoke: 5 steps at 5e-6. If KL per token at step 5 is below 1e-3, the pilot runs at 2e-5.
  - Stop the pilot at step 15 if no C1/C2/G1/G6 rollout has succeeded.
  - Select on dev success over the saved steps plus step 0.

| run | start | smoke KL @5 | pilot LR | steps run | wall (train) | peak reserved | window |
|---|---|---|---|---|---|---|---|
| GE (fallback) | E2 | 5.0e-4 | 2e-5 | 15 of 20 (**stop rule**) | 1,432 s | 13.1 GB | w2 |
| GS | s20w (selected balanced SFT) | 3.0e-4 | 2e-5 | 30 of 30 | 3,263 s | 13.5 GB | w3 |

## Training signal

| run | mean success | mean R4 | zero-variance groups | max KL/token | invented-optional calls | id-copy episodes | refusals | stage success (1 / 2 / 3 / 4) |
|---|---|---|---|---|---|---|---|---|
| GE | 36.7% | 0.41 | 17/60 (28%) | 1.7e-3 | 51 | 2 | 103 / 480 | 50 / 23 / 37 / — |
| GS | 59.1% | 0.76 | 24/120 (20%) | 2.0e-3 | 177 | 10 | 24 / 960 | 66 / 39 / 73 / 56 |

Target-family rollouts that succeeded (successes / rollouts):

| run | C1 | C2 | G1 | G6 |
|---|---|---|---|---|
| GE | 0/40 | 0/32 | 0/16 | 0/40 |
| GS | 44/88 | 0/48 | 55/72 | 62/88 |

- **From E2 there is no learnable signal on the target families,** under R4 as under R3 in Phase 4 (D-046). Every group on those tasks is all-fail, so its advantage is 0, and the stop rule fired at step 15.
- What GE does learn is on the stage-1 single-step families. There it trades E2's refusals for tool calls.
- **From s20w the balanced SFT supplies the missing exploration.** C1, G1 and G6 groups have mixed outcomes, and the run trains on them.
- C2 (retrieve, then calculate) is never solved by either start, so GRPO cannot improve it.
- R4's penalties fired during training: 177 invented-optional calls and 10 id-copy episodes over 960 GS episodes. Per-step clip fraction was 0, as expected for one on-policy update per batch.

## Dev results (192 tasks; selection set)

| model | dev success | Δ vs start (McNemar p; cluster 95% CI) | unnecessary calls | incorrect refusals | multi-step | recovery | invented optionals | max-turn stops | C1 / C2 / G1 / G6 (of 8) | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 | 51.0% | — | 17% | 35.1% | 0% | 0% | 19.8% | 0 | 0 / 0 / 0 / 0 | 74.5% |
| ge010 | 54.7% | +3.6 pp vs E2 (0.21; [−7.8, +16.2]) | 50% | 26.2% | 0% | 0% | 22.6% | 0 | 0 / 0 / 0 / 0 | — |
| ge015 | 54.2% | +3.1 pp vs E2 (0.31) | 50% | 24.4% | 0% | 0% | 21.7% | 0 | 0 / 0 / 0 / 0 | — |
| s20w (step 0) | 57.3% | — | 33% | 2.4% | 30% | 25.7% | 8.3% | 28 | 2 / 1 / 1 / 8 | 77.0% |
| gs010 | 59.4% | +2.1 pp vs s20w (0.22; [−1.0, +6.8]) | **25%** | 1.8% | 28% | 33.3% | 6.9% | 23 | 1 / 1 / 1 / 8 | 78.5% |
| gs020 | 59.9% | +2.6 pp (0.33; [−6.3, +11.5]) | 58% | 1.8% | 43% | 26.5% | 7.7% | 34 | 7 / 1 / 1 / 8 | 77.5% |
| **gs030 (selected)** | **62.5%** | +5.2 pp (0.10; [−7.3, +17.7]) | 63% | 2.4% | 45% | 28.1% | 9.4% | 33 | **8** / 1 / 1 / 8 | 79.0% |

- **gs030 vs E2 on dev:** +11.5 pp. The paired confirmatory test is in the final comparison.
- **Selection:** gs030, by the pre-registered rule.
  - **Over-calling regression.** As GRPO trains the multi-step policy, the unnecessary-call rate on no-tool dev tasks climbs from 33% (s20w) to 63% (gs030). gs030 is above the 40% "severe over-calling" line D-052 set for SFT.
  - The no-tool dev slice is 24 tasks: s20w 8/24 (Wilson CI 18–53%), gs030 15/24 (43–79%). The direction is consistent across steps 20 and 30, and the training pool's no-tool share is small.
- **gs010 is the efficiency-preserving point:** 25% unnecessary calls, +2.1 pp. It was carried to the final window as a post-hoc, exploratory comparison (D-056).

## Conclusions

1. **Reward variation needs a policy that sometimes succeeds.** GRPO from E2 is a null result on the target families, and R4 does not change that.
   - Its only effect is to swap refusals for tool calls on easy families: unnecessary calls go from 17% to 50%.
   - This replicates Phase 4 arm D under the new reward.
2. **Balanced SFT followed by GRPO works on dev for the families that SFT opened:**
   - C1 goes from 2/8 to 8/8;
   - multi-step completion goes from 30% to 45%;
   - success gains are small and not significant at dev size: +5.2 pp, CI includes 0.
3. **The GRPO reward does not hold the tool-use balance.**
   - Correct no-tool answers are rewarded and redundant calls earn nothing, but no-tool tasks make up a small share of the pool.
   - Gains on the call-heavy families therefore come with more calling on tasks that need none.
   - A pool rebalanced toward no-tool and clarification tasks, or a penalty for calls on tasks whose reference path has none, is the obvious next lever. It was not tried in P4-E.
4. **C2 is unsolved** by every model (1/8 at best), so no amount of GRPO from these starts can teach it.

## Limitations

- One seed per run, with 15 and 30 optimizer steps (480 and 960 episodes).
- Dev differences between GRPO steps are within noise.
- The learning rate came from the smoke-KL rule; no LR sweep was run.
- GE's step 20 does not exist because of the stop rule.
