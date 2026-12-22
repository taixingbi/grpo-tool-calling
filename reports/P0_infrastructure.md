# P0 — Infrastructure inventory and resource estimates

Inspected 2026-12-22 15:52 (local time) using **read-only commands only**: `nvidia-smi`, `ps`, `curl` of `/health`, `/v1/models` and `/version`, `df`, `free`, and package-version queries. Nothing was started, stopped or modified on either node. `gpu-node-2` was not contacted.

## gpu-node-1

| Item | Value |
|---|---|
| OS / kernel | Ubuntu 24.04, Linux 7.0.0-42-generic, x86_64 |
| GPU | 1× NVIDIA GeForce RTX 3090, 24,576 MiB, driver 595.71.05, CUDA 13.2 |
| GPU memory in use | **20,207 MiB** (VLLM::EngineCore 20,184 MiB + Xorg 4 MiB). **~4.3 GiB free** |
| GPU utilization at inspection | 0% (idle, P8) |
| CPU / RAM / swap | 20 cores · 31 GiB (24 GiB available) · 8 GiB |
| Disk `/` | 842 GB total, **491 GB free** |
| HF cache | 17 GB: `Qwen/Qwen2.5-7B-Instruct` (15 GB), `BAAI/bge-m3` (2.2 GB). **Qwen2.5-1.5B is not cached** |
| HF token on node | none (`~/.cache/huggingface/token` absent) |
| Docker | present; user `tb` lacks docker-socket permission |
| Python | system 3.12.3; miniconda env `vllm`: Python 3.11, torch 2.10.0, vllm 0.17.1, transformers 4.57.6 (no trl/peft/accelerate) |

### Existing vLLM service: record of original configuration (for later restoration)

```text
PIDs:   171187 (bash launcher), 171246 (vllm serve / APIServer), 171359 (VLLM::EngineCore)
User:   tb        Started: 2026-12-07 (uptime ~15 d 8 h)     Health: GET /health -> 200
Launch: source ~/miniconda3/etc/profile.d/conda.sh && conda activate vllm && \
        setsid nohup env CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 \
        /home/tb/miniconda3/envs/vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct \
        --host 0.0.0.0 --port 8000 --dtype float16 --max-model-len 4096 \
        --gpu-memory-utilization 0.80 --enable-prefix-caching --enable-prompt-tokens-details \
        >> ~/vllm.log 2>&1 < /dev/null &
Served: Qwen/Qwen2.5-7B-Instruct, max_model_len 4096, vLLM 0.17.1
Not set: --enable-auto-tool-choice / --tool-call-parser  -> the OpenAI `tools=` API is unavailable;
         raw prompts rendered with the Qwen template via /v1/completions still work.
Restore check: curl -s localhost:8000/health (200) and /v1/models lists Qwen/Qwen2.5-7B-Instruct
```

The service is `nohup`/`setsid`-launched rather than a systemd unit. Restoration therefore means re-running the launch line above, then checking health. Other projects (`grpo-llm-diagnosis`) appear to use this server; coordinate any window with its owner.

**Implication.** Any training on gpu-node-1 (even 1.5B LoRA) and any 1.5B inference with vLLM needs this service stopped for a window, **with approval**. With 4.3 GiB free, nothing beyond a toy run can coexist with it safely.

## Local workstation (where this repo lives)

macOS (Apple Silicon), Python 3.11.15 venv via uv, pinned [`requirements-cpu.txt`](../requirements-cpu.txt). Docker Desktop is installed but **was not running**, so the `cpu` Docker image is defined but **not yet built or tested**. External disk has 1.7 TB free.

## Resource estimates (to be replaced by measurements in smoke tests)

The method: training FLOPs ≈ 6·N·tokens for LoRA with gradient checkpointing (forward + recompute + backward through frozen weights). The RTX 3090 delivers roughly 71 TFLOPS dense bf16 with fp32 accumulation, and I assume 25–35% utilization. **These are planning numbers, not measurements.**

| Item | Estimate |
|---|---|
| Storage: datasets | ~0.4 GB downloaded now (Glaive 271 MB, BFCL 8 MB, tokenizer 12 MB) + xLAM 96 MB when unblocked |
| Storage: Qwen2.5-1.5B-Instruct weights | 3.1 GB (bf16 safetensors), on gpu-node-1 |
| Storage: Qwen2.5-7B-Instruct | 15.2 GB, **already cached** on gpu-node-1 |
| Storage: LoRA checkpoints | ~35–75 MB each (r=16, attention + MLP projections) |
| GPU memory: 1.5B LoRA SFT, seq 2048, bs 1, grad ckpt, bf16 | ~7–10 GB |
| GPU memory: 1.5B GRPO, 4 generations × 512 tokens, LoRA + vLLM colocate at ~0.3 utilization | ~14–20 GB |
| GPU memory: 7B QLoRA 4-bit SFT, seq 2048 | ~12–16 GB (feasible; ~4–5× slower) |
| GPU memory: 1.5B vLLM inference | ~3 GB weights + KV cache (gpu-memory-utilization 0.5 is ample) |
| Throughput: 1.5B LoRA SFT | ~1.5–3k tokens/s |
| SFT time: 500 examples (smoke) | < 5 min |
| SFT time: 5,000 examples (pilot, ~600 tok/example assumed for xLAM) | ~20–35 min/epoch |
| SFT time: 60,000 examples | ~4–7 h/epoch |
| Baseline time: BFCL full (3,475 prompts, greedy, vLLM, 1.5B) | ~5–15 min incl. model load |
| GRPO time: 20-step smoke | ~20–40 min (generation-bound) |
| Context | BFCL max rendered prompt 6,117 tokens, so **max_model_len ≥ 8,192** for full BFCL. The existing 7B server (4,096) would truncate or reject 0.15% of prompts |
