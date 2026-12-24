# P4 — GPU execution (gpu-node-1 only)

**Hardware and services.**
- **Hardware:** a single RTX 3090 (24 GB) on gpu-node-1.
- **Shared service:** the Qwen2.5-7B-Instruct vLLM server on :8000, which holds 20,205 MiB. It was stopped only inside bounded windows, as the Phase 4 brief allows.
- **gpu-node-2** was never contacted.

**Window procedure.** Each window followed the Phase 3 procedure (`scripts/p3_window_local.sh` → `scripts/gpu/p2_window.sh`):
1. a read-only preflight;
2. SIGTERM to the verified listener PID;
3. the plan run, detached on the node;
4. restore in the EXIT trap, with a separate watchdog as backup;
5. verification: health 200, `/v1/models` lists the 7B, test inference answers "4", GPU memory back to 20,205 MiB.

All CPU work (reward calibration, pools, demonstrations, unit tests, scoring, reports) was done with vLLM running.

## 1. Windows

| window | purpose | downtime (s) | restore verified |
|---|---|---|---|
| w1 | P4-B learning signal: Base/E2 sampled rollouts, G = 4/8 | 343 | ✓ |
| w2 | smoke: C and D, 5 GRPO steps each; E execution SFT | 1,749 | ✓ |
| w3 | arm C pilot: 40 steps, merge, 4 dev evaluations | 4,816 | ✓ |
| w4 | arm D pilot | 4,339 | ✓ |
| w5 | arm F pilot + arm E dev evaluation | 4,839 | ✓ |
| w6 (attempt 1) | aborted, no jobs ran (incident, §3) | 23 | ✓ |
| w6 | final: 6 models; holdouts once, general suite, BFCL ST + MT | 3,584 | ✓ |
| **total** | | **19,693 (5.47 h)** | 7 / 7 |

Every restore was verified: health 200, the 7B model listed (max_model_len 4096), test inference answered "4", GPU memory 20,205 MiB, 0% utilisation.

## 2. Runtime and memory

**GRPO pilots** (40 steps × 32 episodes; per-step means from `train_log_*.jsonl`):

| arm | total train (s) | s/step mean (max) | rollout | reference pass | update | peak reserved / allocated (GB) | final KL/token |
|---|---|---|---|---|---|---|---|
| C | 4,540 | 114 (138) | 46 | 17 | 50 | 13.4 / 13.0 | 0.003 |
| D | 4,069 | 102 (127) | 35 | 17 | 49 | 14.8 / 14.4 | 0.021 |
| F | 4,513 | 113 (156) | 46 | 17 | 50 | 14.9 / 14.4 | 0.004 |

- **Peak memory:** nvidia-smi peaks for the whole training process were 14.1–15.6 GiB.
- **Smoke vs pilot:** the 5-step smoke reached 22.2 GB reserved (23.0 GiB nvidia-smi), before generation chunks were reduced to 16 and `expandable_segments` was enabled (D-046). Both changes left ~9 GB of headroom in the pilots.
- **Merging** 4 adapters on CPU took 41–53 s per arm.
- **Execution SFT (arm E):** 25 steps at ~17 s/step, peak 22.4 GB reserved. The OOM in the post-training reload probe is recorded in D-046.

**Evaluation.**
- Serving our 1.5B models via vLLM on :8100 used 21,495 MiB, by its utilisation setting.
- Dev rollouts (192 tasks) took 7–14 s per checkpoint.
- In the final window, per model:
  - environment dev + holdouts: 16–36 s;
  - general suite (700 prompts): 30–38 s;
  - BFCL multi-turn: 280–381 s for Base/E2/C/D, and 694–696 s for E/F, whose looping tool calls generate many more turns;
  - offline BFCL single-turn dev (300): one vLLM engine each, peak 21.8–22.0 GiB.

## 3. Incident: empty plan in window 6, attempt 1

**What happened.** The new plan file `p4_w6_final.plan` was not copied to the node, which has no git checkout; earlier plans had been copied during CPU prep. `p2_window.sh` did not check the plan before opening the window. It therefore:
- stopped the shared service;
- read no jobs;
- restored the service: downtime 23 s, verified.

The workstation driver then waited about 3 h for a model server that was never started. It was stopped by hand.

**Fixes (D-048):**
- `p2_window.sh` now refuses to open a window, leaving the service untouched, if the plan is missing or has no job lines. It was tested on the node with a comment-only plan: rc 2 and "service NOT stopped", with health 200 and 20,205 MiB afterwards.
- `p3_window_local.sh` now copies the plan to the node and compares its job-line count with the local copy before starting.
- While waiting for a model, `p3_window_local.sh` now checks once a minute whether the node orchestrator is still alive.

**Impact:** no data loss, and no effect on any result. One unnecessary 23 s outage of the shared service.

## 4. Artifacts and storage

- **On the node:** `ckpt/p4/{C,D,E_execsft,F}`, holding adapters for every saved step plus merged models, about 28 GB, on a disk with 430 GB free.
- **Preserved and unmodified:** the original Base model and the frozen E2 checkpoint (merged sha `a682bfe9…`). Every arm only reads them at initialisation; no arm writes to them.
- **Merged checkpoint hashes:** recorded in `results/p4_runs/w*/serve_*.weights_sha256`.
- **Git:** checkpoints, raw episodes and per-task rollouts are not committed (`.gitignore`). Logs, metadata, training logs and the aggregate JSON are committed, after `scripts/check_artifacts.py`.
