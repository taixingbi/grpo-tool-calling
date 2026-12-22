#!/usr/bin/env bash
# EXACT original launch command of the shared Qwen2.5-7B vLLM service on gpu-node-1, copied
# verbatim from the running process (PID 171187 cmdline, recorded 2026-12-22, see
# reports/P0_infrastructure.md). Do not edit: restoration must reproduce the original service.
bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate vllm && setsid nohup env CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 /home/tb/miniconda3/envs/vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.80 --enable-prefix-caching --enable-prompt-tokens-details >> ~/vllm.log 2>&1 < /dev/null & echo started-restored'
