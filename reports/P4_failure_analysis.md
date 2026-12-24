# P4 — Failure analysis (dev and training rollouts)

All numbers are from dev (192 tasks, greedy, Phase 3 pipeline) or from the GRPO training rollouts on the P4 pool. No holdout tasks or results were used here. The selected checkpoints come from D-047: C = c040, D = d020, E, and F = f030.

## 1. Where the dev gains came from

Dev successes by category (out of: A 16, B 40, C 24, D 16, E 16, F 24, G 40, H 16):

| model | A | B semantic | C multi-step | D | E no-tool | F clarify | G recovery | H efficiency | total |
|---|---|---|---|---|---|---|---|---|---|
| Base | 14 | 26 | 0 | 7 | 8 | 8 | 14 | 7 | 84 (43.8%) |
| C c040 | 14 | **30** | 0 | 8 | 8 | 8 | **23** | **14** | 105 (54.7%) |
| E2 | 14 | 23 | 0 | 7 | 12 | 22 | 14 | 6 | 98 (51.0%) |
| D d020 | 14 | **28** | 0 | 8 | 11 | 22 | **24** | 6 | 113 (58.9%) |
| E (exec SFT) | 10 | **35** | 0 | 7 | **1** | 16 | 10 | 7 | 86 (44.8%) |
| F f030 | 13 | 35 | 1 | 11 | 6 | 16 | 10 | 8 | 101 (52.1%) |

- **GRPO from Base or E2 (C, D).** The gain is concentrated in three places: semantic arguments (B), the recovery families it could already sometimes solve (G2 invalid-argument recovery, G3 missing record, G5 permanent failure), and, for C, efficiency (H: fewer wasteful calls). These are behaviours the starting policy already produced *some* of the time. GRPO sharpened them.
- **Execution SFT (E).** The demonstrations transfer: semantic arguments rise to 35/40, the best of any arm, and incorrect refusals fall to zero. But E over-applies tools: it solves 1/16 no-tool tasks, its unnecessary-call rate is 83% on dev, and it hits the 8-turn limit on 39/192 episodes (looping on `search_email`/`get_email`).
- **GRPO after Execution SFT (F).** F recovers part of what SFT broke: no-tool tasks rise from 1 to 6/16, D (disambiguation) from 7 to 11/16, and max-turn terminations halve (39 → 20). It keeps E's semantic-argument gain.

## 2. The previously unreachable families (C1, C2, G1, G6)

Dev solves at 0/8 for every family in every arm, except for these: G6 is 2/8 for E and F, and C2 is 1/8 for f030.

### 2.1 Training rollouts: GRPO had nothing to reinforce

Training episodes on the hard families, all 40 steps (counts are episodes; "var" counts groups with non-zero R3 variance):

| family | C: n / success | D: n / success | F: n / success |
|---|---|---|---|
| C1 search → get | 24 / 0% (3/3 var) | 24 / 0% (3/3) | 24 / 0% (3/3) |
| C2 retrieve → calculate | 128 / 0% (16/16) | 128 / 0% (16/16) | 128 / 0% (16/16) |
| C3 retrieve → update | 48 / 15% | 48 / 15% | 48 / 12% |
| G1 transient retry | 64 / **0%** (6/8) | 64 / **0%** (8/8) | 64 / **31%** (8/8) |
| G6 timeout retry | 32 / **0%** (4/4) | 32 / **0%** (4/4) | 32 / **19%** (4/4) |
| G2 invalid-arg recovery | 32 / 62% | 32 / 62% | 32 / 34% |

- **Arms C and D:** not one successful rollout on C1, C2, G1 or G6 in 248 episodes per arm.
  - The groups did have reward variance, but only through R3's partial-progress and penalty terms (for example, "made the search call" vs "did not").
  - That variance is enough to move behaviour inside the reachable set. It never produced a full success to reinforce, so these families stayed at 0% on dev.
  - This confirms the P4-B prediction: partial-progress shaping is not a substitute for a policy that can occasionally finish the task.
- **Arm F:** the demonstrations make G1 and G6 reachable (31% and 19% of training rollouts succeed), and GRPO then has real successes to reinforce. C1 and C2 stay at 0% in training even for F.
- **Curriculum design limitation:** stage 3 holds five families, so C1 was sampled for only 3 groups (24 episodes) per arm. C2 received 16 groups because it is the only family in stage 5. More C1 exposure might help F, but the training success of 0% suggests the bottleneck is reachability, not sample count.

### 2.2 What the policies do instead (dev)

- **Base, C, D on C1/C2/G1:** mostly no tool call at all. Of 24 such tasks, Base makes no call on 17, c040 on 18 and d020 on 21. They answer, ask a clarifying question ("Could you please provide the start and end dates…?") or decline ("I'm unable to perform that calculation…"). When they do call, they stop after a single `search_email`.
  - GRPO did not change this pattern. The dev gains for C and D come from elsewhere.
- **E and F on C1 and G1, the "one call short" shortcut:** on all 16 dev tasks, both models run `search_email` (retrying correctly after the injected transient error on G1) and then answer with the *email id*: "The ticket reference is em-4305".
  - The answer should be the ticket code inside the email body, which needs a dependent `get_email`. The failed checks are exactly `answer_text` and `evidence (get_email)`.
  - So retry behaviour *was* learned (G1's injected error is handled on 8/8), and the remaining failure is the dependent second call.
  - This also explains why G1 succeeded on 31% of training rollouts but 0% on dev: in the pool, some G1 templates need only the retried search.
- **E and F on C2:**
  - E loops on `search_email` until the turn limit on 6 of 8 tasks.
  - F completes the chain search → get → get → `calculate` on 2 tasks, then reports the wrong quantity ("The largest invoice is $2,146.74" when the difference was asked for). It still loops until max_turns on 5.

## 3. Regressions within the environment (dev)

- **Incorrect refusal:**
  - C rose from 3.6% to 6.5% (6 → 11 of 168 tool-appropriate tasks).
  - D fell from 34.5% to 28.6% but stays far above Base.
  - E and F reduce it to 0–1.8%, so the demonstrations, not GRPO, cure E2's refusal habit.
- **Invented optional filters:** higher for C (22.0 → 26.4%) and D (19.5 → 23.7%), lower for F (16.4 → 13.8%). In R3, an invented filter only forfeits the `args:` progress item, a fraction of the 0.3 progress weight. When the call still returns the right record and the task validates, success (1.0) dominates, so GRPO has almost no pressure against invented filters (P4A §2 and its limitations).
- **Unnecessary tool calls on no-tool tasks:** unchanged for C (high, 66.7%, inherited from Base), +4.2 pp for D, 83% → 71% for F. Execution SFT is the main cause: its demonstrations are mostly tool-using.
- **Unintended state changes:** C 1.6 → 2.6%, D 0 → 1.0%, F 1.6%. Small counts (≤5/192).

## 4. Implications

1. **GRPO at this scale refines; it does not discover.** With G = 8 and 40 steps, families with a 0% start stayed at 0% unless demonstrations first made them reachable.
2. **Demonstrations unlock some multi-step and recovery behaviour, at a price.** Execution SFT gives correct retry behaviour and chain initiation, but also over-calling and looping. GRPO on top (F) partly repairs those side effects while keeping the gains.
3. **The next bottleneck is the dependent second call** (search → get on the found id → answer from the body). A targeted fix is more demonstrations of exactly that dependency from training templates, or a progress item that rewards a `get_*` on an id returned by the earlier search. The latter must be calibrated first, as in P4-A, so that it cannot be farmed.
4. **Reward gaps to fix before scaling:** penalise invented optional filters, and count a final answer that copies an intermediate id instead of the requested field as negative progress.

## 5. Addendum after the final window (holdouts, evaluated once; no further choices were made from them)

- **The "one call short" failure is template-specific.** On holdout_id, E solves C1 6/8, G1 8/8 and G6 5/8, and f030 solves 4/8, 8/8 and 4/8. Base, E2, c040 and d020 solve 0 of these 24. The demonstration-derived retry and search→get behaviour does generalise beyond dev templates. C2 stays at 0 for every model.
- **D's holdout gain is on unseen tools.** X1/X2 timezone families go from 21 to 35 of 60. The multi-step X3 stays at 1/30. So GRPO from E2 mainly improved willingness and accuracy in calling an unfamiliar single tool, consistent with its lower refusal rate (33 → 19%).
- **The over-calling of E and F generalises too:** 96% and 88% unnecessary calls on holdout no-tool tasks, and 100% tool calls on GSM8K-with-tools (P4_regression_analysis §2).
