# P4-E — GPU execution

**Host and service.**
- All GPU work ran on `gpu-node-1` (1× RTX 3090, 24 GB). `gpu-node-2` was not contacted.
- Each window stopped the shared 7B vLLM service (about 20.2 GB resident), ran a pre-verified plan, then restored the service. Restoration is done by the plan's EXIT trap, with a watchdog as backstop.
- After every window the service was verified healthy (HTTP 200 on `/health`, with GPU memory back at 20,205 MiB).

## Pre-flight

All CPU preparation was finished before any window opened. Before stopping vLLM, every window checked the following:

- **Plan:** copied to the node, with its job-line count and sha256 compared against the local copy.
- **Requirements:** every `# requires:` path present on the node (D-048).
- **Node-side guard:** `scripts/gpu/p2_window.sh` refuses a missing or empty plan without stopping the service.
- **Service:** health 200 and an idle queue.

Model-serving jobs that depend on a checkpoint which may not exist (because of the GRPO stop rule) write a skip marker instead of failing.

## Windows

| window | purpose | open (UTC) | close (UTC) | service downtime | jobs | result |
|---|---|---|---|---|---|---|
| w1 | balanced SFT round 1 (S10/S20/S30), BFCL ST dev, serve for dev + general | 02:22 | 03:05 | 2,598 s | 9 | all rc 0; restore 200 |
| w2 | SFT round 2 (S20r/S20w), BFCL ST; fallback GRPO from E2 (smoke + pilot); merges; serve | 03:10 | 04:13 | 3,784 s | 12 | all rc 0; GE stopped at step 15 by rule; ge020 skipped by marker; restore 200 |
| w3 | GRPO from s20w (smoke + 30-step pilot); merges; serve for dev + general | 04:15 | 05:25 | 4,184 s | 7 | all rc 0; gs015 skipped (no early stop); restore 200 |
| w4 | final: BFCL ST ×5; serve 10 models for dev, confirmatory set, general suite, BFCL MT | 05:26 | 06:31 | 3,860 s | 15 | all rc 0; restore 200 |
| **total** | | | | **14,426 s (4.0 h)** | 43 | 4/4 restores verified |

- The brief started at 02:06 UTC. The last restore was verified at 06:31 UTC, 4 h 25 min in, inside the 8-hour limit.
- Phase 4, for comparison, took 7 windows and 19,693 s of downtime.

## Job costs

| job | wall | throughput | peak reserved |
|---|---|---|---|
| balanced SFT (40 steps, round 1) | 712–731 s each | 17.4–17.8 s/step | 12.25 GB |
| balanced SFT (60 steps, round 2) | 726–731 s each | 11.9–12.0 s/step | 12.27 GB |
| GRPO smoke (5 steps) | 493 s (E2), 528 s (s20w) | 98–106 s/step | 12.5 GB |
| GRPO pilot | 1,438 s (E2, 15 steps), 3,269 s (s20w, 30 steps) | 95 s/step (E2), 109 s/step (s20w) | 13.1 / 13.5 GB |
| LoRA merge | 25–36 s for all saved steps | | |
| BFCL ST dev generation (300) | 28–48 s per model | | |
| serving + workstation jobs (full models) | 432–808 s per model | BFCL MT is 355–709 s of this; it is slower for over-calling models (force-terminations) | |
| serving + jobs (env-only models) | 51–87 s per model | | |

- Every SFT save/reload check passed: adapter diff 0, argmax agreement ≥ 0.99.
- Every merged checkpoint served under its own name. Its weight sha256 is recorded in `results/p4e_runs/w*/serve_*.weights_sha256`, which is not committed.

## Incidents and decisions

1. **A running script was edited during window 1.**
   - I edited `scripts/p3_window_local.sh`, adding the skip-marker and orchestrator-death handling, while window 1 was executing it.
   - I restored the exact committed bytes at once, and the window completed normally.
   - The edits were applied only after the window closed, by atomic `mv`.
   - Since then no file used by a running window has been modified.
2. **Per-episode outputs were committed in 505ee33** (D-054).
   - They were model outputs on synthetic environment tasks, plus BFCL and general-suite completions.
   - They contained no prompts, gold answers, third-party rows, credentials or infrastructure details.
   - They were untracked in 37f1f26, with `.gitignore` and `scripts/check_artifacts.py` extended to cover `results/p4e_runs/`. History was not rewritten.
3. **The GRPO stop rule fired as designed** in w2 (GE, step 15). The skip marker kept the driver from waiting on the missing step-20 server.

## Footprint left on the node

- `ckpt/p4e/` holds 32 GB: adapters and merged checkpoints for S10–S30, S20r, S20w, GE and GS. It is outside Git.
- The frozen Phase 4 checkpoints were not modified: E2, C040, D020, E_execsft and F030.
- The disk has 387 GB free. No large downloads were made.
