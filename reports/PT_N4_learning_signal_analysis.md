# Paper 1 — N4: GRPO learning-signal analysis

**Decision:** D-086.

**Status:** **not possible for the N4 arms.** They did not run (OOM; see PT_N4_grpo_pilot_results).

## Available evidence

| Source | Measure |
|---|---|
| Old pool (PT-R6) | after SFT: about 87% all-correct groups, 0.9 informative groups per step, entropy 0.03 |
| Hard-negative pool, one step of uniform GRPO from S-HN | 5 / 8 informative groups; reward mean 0.578; entropy 0.229 |
| Dev probes (PT-N1, old SFT on old dev hard items) | 37% mixed groups; the gold is sampled in 85% of hard items |

**Required metrics not available:**
- all-correct / all-wrong / mixed group frequencies, reward variance and non-zero-advantage frequency over training;
- entropy and KL trajectories;
- correct-answer sampling frequency;
- informative signals per GPU-minute;
- dev accuracy vs training progress.

These require the N4 runs.

**Logging gap found:**
- **What is missing:** the train log records zero-variance groups but **does not split them into all-correct and all-wrong.** The label-anchoring arm would have logged all-wrong groups exactly (as anchored groups); the others would not.
- **Fix for the next run:** log per-step counts of all-correct, all-wrong and mixed groups and of "≥ 1 correct sample". Logging only, not a method change.

**Label anchoring (H3):** any accuracy gain from anchoring would come from **injected supervision** (the gold decision inserted into all-wrong groups). A **supervision-matched control** is required before any RL claim. This is proposed in [PT_N6_followup_plan.md](PT_N6_followup_plan.md): SFT on exactly the anchored (prompt, gold) pairs, at the same count and schedule.
