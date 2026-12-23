# P2 · GPU execution on gpu-node-1

**Summary.**
- Phase 2 used **five service windows** on gpu-node-1 (RTX 3090, 24 GB). One of them was aborted by me after 2 minutes because of a bug in my code (D-026).
- After every window the shared vLLM service (Qwen2.5-7B-Instruct, port 8000) was restored and verified: health 200, `/v1/models` lists the 7B with `max_model_len` 4096, a test inference answered "4", and GPU memory was back at 20,205 MiB.
- gpu-node-2 was never contacted.
- No paid APIs were used.

## Procedure (Phase 1 procedure with the Phase 2 corrections)

| Requirement from the brief | Implementation |
|---|---|
| CPU preparation first | All of the following ran with the service up: data audit, masking tests, tokenized mixtures (hash-verified on the node), a CPU dry run of the trainer on the node, prompt hashes, and a preflight check of the service identification (`CHECK_ONLY=1 window_open.sh`) |
| No broad process matching | `window_open.sh` takes the PID from the socket **listening on :8000** (`ss -ltnpH`). It requires exactly one listener, compares that PID's full argv **byte for byte** with the recorded command and checks the owner is `tb`. Only then does it send SIGTERM to that one PID. Phase 1's `pgrep -f` was removed |
| No blocking tee on the launch | `window_close.sh` launches the verbatim original command detached (`bash vllm_original_launch.sh >> window.log 2>&1 < /dev/null &`) |
| Exact target before termination | Our own jobs are stopped only through their recorded pidfiles (process group of the job's own `setsid` leader) |
| Bounded timeouts | curl `-m5`/`-m60`; SIGTERM wait ≤ 120 s; GPU-free wait ≤ 120 s; health wait ≤ 600 s; every job has a `MAX_S` limit (`wait_job.sh`) |
| Reliable restoration | `p2_window.sh` runs **on the node**, detached (`setsid nohup`). Its EXIT trap always runs `window_close.sh`: after job failure, an error or a signal. A detached watchdog with a deadline is the second line of defence. A lost SSH session cannot leave the service down |
| Verification after restore | Health 200, `/v1/models` (model id and `max_model_len` 4096), test chat completion ("What is 2+2?" → "4"), GPU memory and listener PID recorded |
| Downtime and memory recorded | `stopped_at` / `healthy_at` timestamps; per-job 1 Hz `nvidia-smi` trace (`*.gpu.csv`); torch peak allocated/reserved in every training summary |
| Not left stopped for CPU work | Every window contains only GPU jobs. All scoring, analysis and report writing ran with the service up |

## Windows

| # | Purpose | Stopped → healthy | Downtime | Jobs | Outcome |
|---|---|---|---|---|---|
| 1 | SFT smoke (20 steps) + dev eval | 20:22:43 → 20:27:23 | **280 s** | train 164 s, dev 53 s | ✓ |
| 2a | Pilot (aborted) | 20:32:11 → 20:35:45 | **214 s** | E0 dev 33 s; E1 train stopped after ~2 min | Aborted by me: gradient accumulation was 1, not 16 (D-026). Service restored by the trap |
| 2 | Pilot E0 rerun + E1–E4 | 20:38:19 → 21:54:40 | **4,581 s** (76 min) | E0 dev 32 s; 4 × (train ~1,085 s + dev ~30 s) | ✓ |
| 3 | E0 / E2 reruns + 20k scale-up | 21:59:32 → 23:12:58 | **4,406 s** (73 min) | dev reruns 47 + 33 s; train 4,215 s; dev 30 s | ✓ |
| 4 | Final: holdout (E0, E2), confirmatory (E0, E2), sequential latency (E0, E2) | 23:14:52 → 23:22:44 | **472 s** | holdouts 180 + 165 s; confirmatory 20 + 20 s; latency 30 + 30 s (wall, incl. engine load) | ✓ (health 200 after 25 s) |

**Total Phase 2 service downtime: 9,953 s (2 h 46 min) over 5 windows.** In each window it ran from SIGTERM to health 200. Between windows the service was up for 2–5 minutes each time, while scoring and the next decision ran on the CPU. Every restore was verified: health 200, `/v1/models` serves `Qwen/Qwen2.5-7B-Instruct` with `max_model_len` 4096, the test inference answered "4", and GPU memory returned to 20,205 MiB.

## Measured performance

| Job | Wall | Peak GPU memory (nvidia-smi) | torch peak allocated / reserved | Mean util |
|---|---|---|---|---|
| Smoke train (20 steps, eval batch 4) | 164 s | **24,037 MiB** (of 24,576) | 11.2 / 23.1 GB | 88% |
| Pilot train E1 / E2 / E3 / E4 (312 steps, eval batch 1) | 1,094 / 1,090 / 1,085 / 1,069 s | 14.2 / 14.2 / 19.3 / 16.9 GB | 7.5 / 13.6–18.5 GB | 92–93% |
| 20k train (1,250 steps + 6 eval passes) | 4,215 s | see `p2_S20k_train.gpu.csv` | 9.0 / 22.9 GB | |
| vLLM dev generation (300 prompts, merged bf16) | 28–53 s (12–15 s of generation) | ~21.8–22.2 GB (`gpu_memory_utilization` 0.85 pre-allocation) | n/a | 41–71% |
| vLLM holdout generation (3,175 prompts) | base 164.8 s (1,436 output tok/s); E2 150.1 s (1,062 tok/s; outputs 33% shorter) | ~22.2 GB | n/a | |
| Sequential single-stream latency (50 smoke prompts) | base mean 0.352 s, p50 0.250, p90 0.646; E2 mean 0.288 s, p50 0.234, p90 0.431 | | | |

- **Training throughput:** 3.0–3.3 s per optimizer step (16 rows × ~540 tokens), about 2.6k tokens/s, steady over 1,250 steps. GPU utilisation ~92% leaves no room for concurrent runs.
- **Eval-batch issue:** the smoke run's eval at batch 4 came within 0.5 GB of the card limit (full-vocabulary fp32 logits). Eval batch 1 fixed it for the pilots. The 20k run reached 22.9 GB reserved, because the extra pre-training evaluation pass grew the allocator cache. That is still within the card.
- **Estimate vs measurement:**
  - The smoke test predicted ~19 min of training per pilot; measured 17.6–18.0 min, plus ~1 min of evals.
  - The full-pool run (57,700 rows, 3,606 steps) was estimated at ~3.1 h. It was not run (D-030).

## Incidents

1. **Gradient-accumulation bug (window 2a).**
   - My comment swallowed the `gradient_accumulation_steps` argument. The logged `epoch` field gave it away after ~2 min.
   - I killed only my own job's process group (PID from its pidfile, its process line checked first). The orchestrator trap restored the service.
   - Fix: a guard that asserts that every optimisation argument equals the config (D-026).
2. **Local SSH session left attached** when launching window 1, because the remote background process held the channel. This had no effect: the orchestrator runs in its own session on the node. Later launches use a subshell `( … & )`.
3. No other incident. No process other than our own jobs and the one verified service listener was signalled.
