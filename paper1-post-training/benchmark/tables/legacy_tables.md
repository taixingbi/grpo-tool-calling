# Legacy benchmark tables (identical items within each benchmark; NOT comparable with UTRB-v1)

## pt_confirm_r1

| Method | n | Joint | NO_CALL | Correct tool |
|---|---:|---:|---:|---:|
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 1688 | 96.0 | 92.6 | 97.2 | 
| Original SFT (seed 42) | 1688 | 94.3 | 96.4 | 93.6 | 
| Filtered GRPO (D2, step 50) | 1688 | 94.0 | 96.6 | 93.0 | 
| SFT -> GRPO (D, step 50) | 1688 | 93.9 | 96.6 | 92.9 | 
| Original SFT seed 43 | 1688 | 93.7 | 95.7 | 92.9 | 
| Original SFT seed 44 | 1688 | 93.0 | 96.2 | 91.8 | 
| Extended GRPO (C, step 300) | 1688 | 90.3 | 93.2 | 89.2 | 
| Qwen2.5-7B-Instruct (shared service) | 1688 | 90.2 | 95.5 | 88.3 | 
| Original GRPO seed 43 (step 150) | 1688 | 89.6 | 91.4 | 89.0 | 
| Original GRPO from base (C, step 150) | 1688 | 89.3 | 91.0 | 88.8 | 
| Original GRPO seed 44 (step 150) | 1688 | 87.9 | 93.2 | 85.9 | 
| Qwen2.5-1.5B-Instruct (base) | 1688 | 84.2 | 82.9 | 84.7 | 

## pt_f_scale

| Method | n | Joint | NO_CALL | Correct tool | K=5 | K=10 | K=20 | K=50 | K=100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 1500 | 86.4 | 79.8 | 89.2 | 89.7 | 89.0 | 87.7 | 83.3 | 82.3 |
| Original SFT seed 44 | 1500 | 80.4 | 85.8 | 78.1 | 87.7 | 84.7 | 82.3 | 75.7 | 71.7 |
| SFT -> GRPO (D, step 50) | 1500 | 79.8 | 86.0 | 77.1 | 86.7 | 85.0 | 79.7 | 76.3 | 71.3 |
| Original SFT (seed 42) | 1500 | 79.7 | 84.4 | 77.6 | 86.0 | 84.3 | 80.7 | 75.7 | 71.7 |
| Original SFT seed 43 | 1500 | 79.2 | 84.7 | 76.9 | 86.0 | 85.0 | 80.0 | 72.7 | 72.3 |
| Qwen2.5-7B-Instruct (shared service) | 1500 | 76.7 | 84.9 | 73.2 | 85.3 | 81.0 | 77.7 | 71.7 | 68.0 |
| Original GRPO seed 44 (step 150) | 1500 | 70.2 | 74.9 | 68.2 | 81.3 | 76.0 | 71.7 | 63.3 | 58.7 |
| Original GRPO seed 43 (step 150) | 1500 | 70.1 | 72.0 | 69.3 | 81.3 | 75.0 | 73.0 | 63.0 | 58.3 |
| Original GRPO from base (C, step 150) | 1500 | 69.0 | 68.7 | 69.1 | 80.7 | 74.7 | 72.3 | 62.0 | 55.3 |
| Qwen2.5-1.5B-Instruct (base) | 1500 | 62.5 | 60.7 | 63.3 | 76.7 | 68.0 | 63.0 | 54.3 | 50.7 |

