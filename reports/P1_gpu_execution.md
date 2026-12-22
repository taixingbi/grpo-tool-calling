# P1: GPU execution on gpu-node-1

**Summary.** One consolidated window, authorized in the Phase 1 instructions. The shared Qwen2.5-7B vLLM service was down for **9 min 46 s**: stopped at 17:53:12 and serving again at 18:02:58 (EST, 2026-12-22). All Phase 1 GPU runs completed inside that window. The service was restored with its exact original command and verified healthy. **gpu-node-2 was not contacted.** No process other than the service and our own runs was touched.

## Before the window

| Check | Result |
|---|---|
| CPU-side implementation and tests | Done. 68 tests passed; scorer validated at 99.998% on 43,402 cases |
| Model download and verification | `Qwen/Qwen2.5-1.5B-Instruct@989aa79` in the HF cache (2.9 GB). `model.safetensors` sha256 `dd924a11…c6d3ee` equals the Hub LFS oid |
| Separate GPU environment | `~/grpo-tool-calling/.venv-gpu` (system Python 3.12; vllm 0.17.1, torch 2.10.0+cu128, transformers 4.57.6; 10 GB). Frozen to [`requirements-gpu.lock`](../requirements-gpu.lock). **The existing `vllm` conda env was not modified** |
| Prompts | Rendered and hashed locally, copied to the node, and re-hashed per prompt before generation |
| Original configuration recorded | [`scripts/gpu/vllm_original_launch.sh`](../scripts/gpu/vllm_original_launch.sh) holds the launch line. It was compared with `/proc/171187/cmdline` and is **identical**, apart from the trailing echo marker |
| Restart procedure checked | `bash -n` on all scripts. `conda activate vllm` works, and that env's vLLM is 0.17.1. The 7B snapshot `a09a354` is cached. `~/vllm.log` is writable. The close script's verification step was run against the live service |
| Failure-safe cleanup | `window_open.sh` arms a **detached watchdog** (`setsid nohup`) before stopping anything. Unless the window is closed first, it forcibly restores the service at a deadline (90 min). `window_close.sh` stops only our own recorded inference process groups, waits for the GPU to free, relaunches, polls `/health` for up to 10 min, and checks that `/v1/models` serves Qwen2.5-7B-Instruct with `max_model_len` 4096 |
| Preflight at open | `/health` 200; `vllm:num_requests_running` = 0 and `num_requests_waiting` = 0; API server PID 171246, engine core 171359; GPU 20,207 MiB |

## Timeline (from `results/p1_runs/window.log` and `~/vllm.log`)

| Time | Event |
|---|---|
| 17:53:10 | Preflight OK. Watchdog PID 375177 armed, forced restore at 19:23:10 |
| 17:53:12 | `SIGTERM` to the API server (171246). The engine core exited with it. GPU memory 15 MiB. The original launcher shell (171187) exited by itself when its child ended |
| 17:53:2x–17:53:51 | P1-B smoke (50). Scored locally before continuing: 78%, scorer agreement 50/50 |
| 17:54–18:02 | P1-C pilot (300) → P1-D holdout (3,175) → BFCL-prompt condition (3,475) → determinism rerun (300) → sequential latency run (50). Each stage loads the model fresh |
| 18:02:34 | Restore launched (`vllm_original_launch.sh`) |
| **18:02:58** | **Service up**: "Application startup complete". 7B weights 14.25 GiB, KV cache 3.98 GiB |
| 18:13:26 | Verification finished (`/v1/models` matches; GPU 20,205 MiB; watchdog stopped). Delayed by the incident below; the service itself was up from 18:02:58 |

## Incident: the close script blocked (fixed; the service was unaffected)

**What happened.** `window_close.sh` piped the original launch line through `tee`. That launch line leaves its `bash -c` parent alive, as the original launcher 171187 did for 15 days. So the pipe never reached end-of-file, and the close script blocked after starting the service. It never reached its health-poll and verification steps.

**Detection.** After about 10 minutes without output I checked `~/vllm.log` directly. The service had started at 18:02:58 and `/health` returned 200.

**Recovery.**

1. Stopped my local SSH command.
2. Stopped my own blocked close script (PID 377044) and its orphaned `tee` (PID 377072).
3. Fixed the script: the launch now runs detached, without a pipe.
4. Re-ran it. It saw the healthy service and completed verification.

The watchdog had stayed armed throughout, so it would also have finished the verification at 19:23.

**A mistake made during recovery.** A `pgrep -f` pattern meant for the stuck script also matched the shell of my own SSH command, which then killed its own session (PID 377544). No other process was affected. Later steps targeted exact PIDs only.

**Lesson, applied in the fixed script.** Never pipe a launcher that leaves a parent alive. Never `pgrep -f` with a pattern that appears in the command line of the shell running it.

## Post-window verification

| Check | Result |
|---|---|
| `/health` | 200 |
| `/v1/models` | `Qwen/Qwen2.5-7B-Instruct`, `max_model_len` 4096 (identical to the pre-window `pre_models.json`) |
| `/version` | 0.17.1 |
| Chat completion ("What is 2+2? Answer with one number.") | `'4'` |
| GPU memory | 20,205 MiB (before: 20,207 MiB) |
| Processes | Launcher 377075 → API server 377081 → engine core 377134; same structure and command line as the original |
| Watchdog | stopped; `state/closed` written |
| Left on the node | `~/grpo-tool-calling` (venv 10 GB, run outputs) and the 1.5B model in the HF cache (2.9 GB). Both are kept for Phase 2 |

## Resource use

| Run | n | Load (s) | Generation (s) | Prompt / output tokens | Truncated | Peak GPU memory | Mean GPU util. |
|---|---|---|---|---|---|---|---|
| p1b_smoke_native | 50 | 21.0 | 3.2 | 32,722 / 3,088 | 0 | 21,717 MiB | 15% |
| p1c_pilot_dev_native | 300 | 16.2 | 14.3 | 198,602 / 18,116 | 0 | 22,017 MiB | 48% |
| p1d_full_holdout_native | 3,175 | 10.7 | 166.8 | 2,114,539 / 250,326 | 15 | 21,773 MiB | 92% |
| p1d_full_all_bfclprompt | 3,475 | 10.0 | 177.9 | 2,281,346 / 268,300 | 13 | 21,985 MiB | 93% |
| p1x_determinism_dev_native | 300 | 9.8 | 14.4 | 198,602 / 18,116 | 0 | 22,161 MiB | 59% |
| p1x_latency_smoke_native (sequential) | 50 | 9.7 | 17.6 | 32,722 / 3,063 | 0 | 21,493 MiB | 60% |

- **Peak memory** is dominated by vLLM's preallocation (`gpu_memory_utilization` 0.85, 16.5 GiB of KV cache). The model weights use 2.89 GiB.
- **Totals:** 6.5 minutes of generation and about 1.3 minutes of model loading, covering 7,350 generations.
- **Engine settings:** bf16, max_model_len 16,384 (longest prompt 6,120 plus 4,096 generated tokens), prefix caching off, seed 42.
