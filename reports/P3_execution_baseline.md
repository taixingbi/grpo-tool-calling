# P3 · Execution baseline: oracle, random, base, E2

**Summary.**
- **Primary comparison (pre-registered, D-037):** on the three holdouts pooled (n = 402), the frozen SFT model **E2 is worse than the base model**.
  - Task success is 32.1% vs 37.3%: **−5.2 pp** [−9.2, −1.5], 21 fixed / 42 broken, exact McNemar p = 0.011.
  - A bootstrap that resamples whole templates, accounting for correlated tasks, gives [−13.6, +2.8]. The loss is therefore concentrated in a few templates rather than uniform.
- **Where E2 loses:**
  - **Spurious refusals:** "I can't book appointments", "I don't have access to your personal notes" (24 of 42 newly broken holdout tasks).
  - **Tool-required recall:** 0.88 → 0.74.
- **What SFT fixed (Phase 2 effect, reproduced here):** E2 makes far fewer unnecessary tool calls on no-tool tasks (33% → 8%) and has higher argument-schema validity (86% → 97%).
- **Both models:**
  - near zero on multi-step tasks (15–18%);
  - **never** recover from a transient tool failure (0 recoveries in 62 and 33 recoverable episodes);
  - near the floor on BFCL multi-turn (3.5% / 4.9%).
- **Execution-grounded headroom for GRPO is large.** The pre-registered Phase 4 readiness criteria are met (see the end).

## Setup (fixed before any model output; D-037)

| | |
|---|---|
| Models | Base Qwen2.5-1.5B-Instruct @989aa79; E2 merged bf16 (`a682bfe9…`, verified on the node at serve time) |
| Prompt | Fixed system prompt (`d1204009…`) + task prompt; all 15 tools via the native Qwen2.5 template; identical for both models |
| Decoding | Greedy (temperature 0, top_p 1, top_k −1, repetition penalty 1; model generation config ignored); ≤ 1,024 tokens per turn; vLLM 0.17.1, prefix caching on, `max_model_len` 32,768 |
| Budgets | 8 model turns, 10 tool calls, 12,000 prompt tokens |
| Tasks | Full set, 1,074 tasks, identical instances and seed 0 for both models; each episode in a fresh environment |
| Order | Window 1: smoke (16) → pilot (80), both models. Window 2: full set, general suite, BFCL multi-turn, sequential latency, E2 train sampling |
| Scripted policies | Oracle and random valid-tool, run in-process on the same tasks |

## Task success

| Split | n | Oracle | Random | Base | E2 | Δ (E2 − base) | Template-cluster 95% CI | Fixed / broken | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| train | 480 | 100% | 0.2% | 45.4% | 44.4% | −1.0 | [−10.4, +9.2] | 46 / 51 | 0.68 |
| dev | 192 | 100% | 0.5% | 43.8% | 51.0% | +7.3 | [−4.2, +19.8] | 23 / 9 | 0.020 |
| holdout_id | 192 | 100% | 0.5% | 47.9% | 37.5% | **−10.4** | [−23.4, +2.6] | 9 / 29 | 0.0017 |
| holdout_unseen_family | 120 | 100% | 0.8% | 30.8% | 29.2% | −1.7 | [−6.0, +1.7] | 1 / 3 | 0.63 |
| holdout_unseen_tool | 90 | 100% | 0% | 23.3% | 24.4% | +1.1 | [−21.1, +24.5] | 11 / 10 | 1.0 |
| **All holdouts (primary)** | **402** | **100%** | **0.5%** | **37.3%** [32.7, 42.1] | **32.1%** [27.7, 36.8] | **−5.2** [−9.2, −1.5]¹ | [−13.6, +2.8] | 21 / 42 | **0.011** |
| All 1,074 | | 100% | | 42.1% | 41.0% | | | | |

¹ Paired bootstrap over tasks. Wilson intervals for the rates.

- **Dev and `holdout_id` disagree in sign** (+7.3 vs −10.4 pp). Each is one held-out template per family; the difference is driven by a handful of templates.
  - **Dev:** E2 gains on F2 (+8/8), F3 (+6/8), E2 (+4/8) and H1.
  - **`holdout_id`:** E2 loses on F3 (7/8 → 0/8), B3 (6 → 1), D1 (7 → 2), E1 (7 → 3).
- **The template cluster CIs include 0** for every split. Per-template effects are large and of both signs: the effect of SFT depends on phrasing.

### By category, holdouts pooled

| Category | n | Base | E2 | Δ pp | McNemar p |
|---|---|---|---|---|---|
| A single step | 16 | 75.0% | 81.2% | +6.3 | 1.0 |
| B semantic arguments | 70 | 27.1% | 20.0% | −7.1 | 0.27 |
| C multi-step | 114 | 12.3% | 9.6% | −2.6 | 0.63 |
| D disambiguation | 46 | 50.0% | 30.4% | **−19.6** | **0.012** |
| E no tool | 16 | 93.8% | 68.8% | −25.0 | 0.13 |
| F clarification | 24 | 62.5% | 58.3% | −4.2 | 1.0 |
| G failure recovery | 70 | 62.9% | 62.9% | 0.0 | 1.0 |
| H efficiency | 46 | 17.4% | 17.4% | 0.0 | 1.0 |

Success by category over all splits (base / E2): A 85 / 85, B 42 / 39, C 9 / 8, D 49 / 45, E 60 / 58, F 58 / 51, G 46 / 55, H 31 / 24 (%).

## Secondary metrics (holdouts pooled)

| Metric | Oracle | Random | Base | E2 |
|---|---|---|---|---|
| Task success | 100% | 0.5% | 37.3% | 32.1% |
| Invocation precision / recall / F1 (tool-required vs no-tool tasks) | 1 / 1 / 1 | 0.94 / 0.75 / 0.84 | 0.972 / **0.881** / 0.924 | **0.992** / 0.742 / 0.849 |
| Confusion (TP / FP / FN / TN) | 318 / 0 / 0 / 24 | 240 / 14 / 78 / 10 | 280 / 8 / 38 / 16 | 236 / 2 / 82 / 22 |
| Tool selection accuracy (all tools relevant + required tools tried) | 100% | 2.5% | 63.9% | 68.2% |
| Semantic argument accuracy (argument-bearing checks, given required tools succeeded) | 100% | 37.5% | 92.9% (118/127) | 91.7% (111/121) |
| Argument schema validity (call level) | 100% | 100% | 86.4% | **97.0%** |
| Execution success rate (call level, injected failures excluded) | 96.9%² | 65.0% | 77.4% | 80.7% |
| Multi-step completion | 100% | 0% | 18.0% | 15.6% |
| Failure recovery (recoverable errors met) | 100% | 0% | **0 / 62** | **0 / 33** |
| Permanent failure correctly stopped | 100% | 100% | 8 / 8 | 8 / 8 |
| Unnecessary clarification (tasks that need action) | 0% | 0% | 23.8% | 13.2% |
| Unnecessary tool call (no-tool tasks) | 0% | 58% | 33.3% (8/24) | 8.3% (2/24) |
| Unintended state modification | 0% | 8.0% | 0.5% | 0.5% |
| Max-step / limit termination | 0% | 0% | 0% | 0% |
| Avg tool calls per task | 1.35 | 1.43 | 0.82 | 0.76 |
| Avg model turns | — | — | 1.80 | 1.70 |
| Avg prompt / output tokens per episode | — | — | 6,265 / 71 | 5,905 / 53 |
| Simulated cost / latency per episode | 1.99 / 366 ms | 1.93 / 270 ms | 1.08 / 231 ms | 1.12 / 241 ms |

² Includes the oracle's deliberate invalid or missing-record calls in G2/G3.

- **Unnecessary clarification:** computed over all 378 tool-expecting holdout tasks. It is the share of episodes that end by asking a question without having used a required tool. E2's lower rate is mostly because it *refuses* instead of asking (see the failure analysis).
- **Semantic argument accuracy:** conditional on all required tools having succeeded, so it is high for both models. Argument errors that leave a call valid but wrong usually surface as answer failures; the failure analysis attributes them with an oracle-argument diff.

## Latency and tokens

| | Base | E2 |
|---|---|---|
| **Measured, sequential (one episode at a time, 40 pilot tasks):** mean / p50 / p90 per request | 0.269 / 0.264 / 0.380 s | 0.233 / 0.208 / 0.332 s |
| Measured, sequential, per episode (inference) | 0.485 s | 0.408 s |
| Measured tool execution (handler wall-clock) per episode | 0.06 ms | 0.06 ms |
| **Simulated** tool latency per episode (same 40 tasks) | 279 ms | 297 ms |
| Full-set throughput (32 concurrent episodes) | 1,074 episodes in 38.4 s | 1,074 in 28.5 s |
| Tokens, full set (prompt / output) | 6.86 M / 85.7 k | 6.44 M / 59.4 k |

- **Simulated vs measured latency:** simulated latency is an accounting quantity (per-tool constants, timeouts charged at 5 s); measured latency is real. They are reported separately and never added together.
- **Concurrent latency:** the per-request latency inside the 32-way concurrent runs is queueing-dominated and is not a latency measurement.

## BFCL v4 multi-turn (independent benchmark, evaluation only; D-036)

| Variant (200 each) | Base | E2 |
|---|---|---|
| base | 6.0% | 7.0% |
| miss_func | 1.0% | 3.5% |
| miss_param | 4.0% | 4.5% |
| long_context | 3.0% | 4.5% |
| **Overall (800)** | **3.5%** | **4.9%** |

- **Paired:** +1.4 pp; scenario-cluster 95% CI [+0.4, +2.6]; 12 fixed / 1 broken. Scenario-level sign test: 9 better / 1 worse, p = 0.021. The naive entry-level McNemar (p = 0.003) overstates certainty because the 4 variants share scenarios.
- **Failure types, base / E2:**
  - state mismatch 348 / 409;
  - execution-response mismatch 237 / 239;
  - empty turn 168 / 60 (E2 acts more often);
  - context overflow > 32,768 tokens in long_context 17 / 41 (scored as failures, as the official runner would);
  - forced quit after 20 steps 2 / 12.
- **Execution:** 6,126 / 6,703 generations; the sidecar executed 3,396 / 3,785 calls with 0 non-literal rejections. Calls to unknown names (23 / 20) got the official error string.
- **Interpretation:** a 1.5B model is at the floor of this benchmark. It can detect large regressions later, not small gains.

## GPU usage and service restoration

| Window | Purpose | Shared service down | Our jobs | GPU memory (our server) | Restore check |
|---|---|---|---|---|---|
| 1 | smoke + pilot, base and E2 | **118 s** (07:51:13 → 07:53:11 ET) | base server 46 s, E2 38 s | 21.6 GB (vLLM pre-allocation at 0.85 utilization) | health 200 after 25 s; `/v1/models` = Qwen2.5-7B-Instruct, `max_model_len` 4096; test inference "4"; GPU 20,205 MiB |
| 2 | full evaluation | **958 s** (07:59:07 → 08:15:05 ET) | base server 396 s, E2 527 s | 21.5 GB | same checks, all passed |

- **Total Phase 3 downtime:** 1,076 s (17.9 min).
- **Procedure:** the Phase 2 procedure, unchanged:
  - verified listener PID and argv before SIGTERM;
  - detached on-node orchestrator with an EXIT-trap restore, plus a watchdog (75 and 230 min);
  - `MAX_S`-bounded jobs;
  - restoration verified by health, model list, test inference and GPU memory.
- **Serving isolation:** our server listened on 127.0.0.1:8100 only and was reached through an SSH tunnel.
- **Scope:** all environment execution, validation and scoring ran on the workstation CPU; gpu-node-2 was never contacted; no paid API was used.

## Phase 4 readiness (pre-registered criteria, D-038)

| Criterion | Result | Met |
|---|---|---|
| 1. All environment quality gates pass | 12 / 12 on 1,154 tasks | ✓ |
| 2. Headroom: E2 holdout success ≤ 90% | 32.1% | ✓ |
| 3. Learnability: ≥ 25% of train tasks with mixed outcomes under E2 sampling (T = 1.0, n = 4) | **40.0%** (192 / 480); all-fail 207, all-pass 81; pass@1 36.2%, pass@4 56.9% | ✓ |
| 4. Reward components separate the reference behaviours | 8 / 8 behaviours distinct (`results/P3_reward_examples.json`) | ✓ |
| 5. General-capability baseline for base and E2 | established (`P3_general_capability_regression.md`) | ✓ |
| 6. Shared service restored and verified after every window | 2 / 2 | ✓ |

The criteria do not pick the GRPO starting checkpoint. Given the result above, that choice is raised in the stop-gate recommendation.
