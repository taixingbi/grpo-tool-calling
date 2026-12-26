# UTRB-v1: forced-choice tool discrimination (D-094) — a separate protocol, never mixed with joint routing

Tool items only (2105); the model must pick one candidate (LLMs: vLLM structured choice over the candidate names; retrieval routers: argmax score; random: a uniform candidate). **Kimi K3.1: not available** (no constrained decoding on Bedrock).

| Method | Forced choice | K=5 | K=10 | K=20 | K=50 | K=100 | Seen | Unseen | Held-out fam. | High density | Unambig. high density | vs original SFT [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Original SFT seed 44 · | 82.8 | 90.7 | 85.8 | 83.6 | 77.9 | 76.2 | 80.9 | 90.1 | 79.4 | 70.2 | 85.5 | +0.5 [-0.9, +1.8] |
| SFT -> GRPO (D, step 50) | 82.6 | 90.0 | 86.2 | 83.1 | 77.4 | 76.0 | 81.3 | 91.0 | 77.2 | 70.8 | 86.0 | +0.2 [-0.1, +0.5] |
| Filtered GRPO (D2, step 50) | 82.6 | 89.3 | 86.5 | 83.1 | 77.4 | 76.5 | 81.0 | 91.0 | 77.3 | 71.0 | 85.5 | +0.2 [-0.2, +0.6] |
| Original SFT (seed 42) · | 82.4 | 89.8 | 86.2 | 82.9 | 77.2 | 75.8 | 81.2 | 90.5 | 77.0 | 70.4 | 86.0 | reference |
| Calibrated original SFT (dev threshold on S1) | 82.4 | 89.8 | 86.2 | 82.9 | 77.2 | 75.8 | 81.2 | 90.5 | 77.0 | 70.4 | 86.0 | +0.0 [+0.0, +0.0] |
| Combined router: S-HN detector + original-SFT chooser | 82.4 | 89.8 | 86.2 | 82.9 | 77.2 | 75.8 | 81.2 | 90.5 | 77.0 | 70.4 | 86.0 | +0.0 [+0.0, +0.0] |
| Dynamic-sampling GRPO (N4, step 50) | 82.3 | 90.0 | 86.0 | 84.1 | 77.7 | 73.9 | 81.9 | 90.1 | 77.2 | 72.6 | 90.5 | -0.1 [-1.6, +1.5] |
| Original SFT seed 43 · | 82.2 | 88.8 | 87.4 | 83.4 | 76.7 | 74.6 | 80.9 | 90.5 | 76.8 | 71.0 | 85.0 | -0.2 [-1.5, +1.1] |
| Uniform GRPO (N4, step 25) | 82.0 | 90.0 | 85.8 | 82.9 | 77.7 | 73.6 | 81.8 | 89.8 | 76.6 | 72.4 | 90.0 | -0.4 [-1.9, +1.1] |
| Label-anchoring GRPO (N4, step 25) | 82.0 | 90.0 | 85.8 | 82.9 | 77.7 | 73.4 | 82.1 | 89.6 | 76.5 | 71.9 | 90.0 | -0.4 [-1.9, +1.1] |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 82.0 | 90.0 | 85.8 | 82.9 | 77.7 | 73.4 | 82.1 | 89.6 | 76.5 | 71.9 | 90.0 | -0.4 [-1.9, +1.1] |
| Hard-negative SFT, merged (GRPO start) | 81.8 | 90.0 | 85.8 | 82.9 | 77.4 | 72.7 | 81.6 | 89.8 | 76.3 | 71.3 | 90.0 | -0.6 [-2.1, +0.9] |
| Hard-negative SFT (N3) | 81.7 | 90.0 | 85.3 | 82.9 | 77.4 | 72.7 | 81.5 | 89.6 | 76.2 | 71.5 | 89.5 | -0.7 [-2.2, +0.8] |
| Calibrated hard-negative SFT (dev threshold on S1) | 81.7 | 90.0 | 85.3 | 82.9 | 77.4 | 72.7 | 81.5 | 89.6 | 76.2 | 71.5 | 89.5 | -0.7 [-2.2, +0.8] |
| Qwen2.5-7B-Instruct (shared service) | 79.8 | 87.2 | 83.1 | 80.3 | 74.8 | 73.4 | 79.4 | 84.5 | 75.2 | 67.8 | 83.5 | -2.6 [-5.0, -0.2] |
| Matched-control SFT (N3) | 78.2 | 87.9 | 82.0 | 78.6 | 72.0 | 70.3 | 76.3 | 86.7 | 73.2 | 64.2 | 82.0 | -4.2 [-5.6, -2.9] |
| Curriculum SFT (N3) | 76.9 | 84.8 | 82.9 | 79.1 | 71.0 | 66.8 | 78.7 | 85.6 | 68.7 | 65.6 | 84.0 | -5.5 [-7.1, -3.8] |
| Extended GRPO (C, step 300) | 72.6 | 84.1 | 78.6 | 72.2 | 68.7 | 59.6 | 70.3 | 83.6 | 65.8 | 56.8 | 74.0 | -9.7 [-11.5, -8.0] |
| bge-m3 embedding routing | 72.5 | 78.2 | 74.3 | 72.0 | 69.6 | 68.7 | 65.5 | 80.8 | 73.0 | 57.7 | 71.5 | -9.8 [-13.5, -6.2] |
| Original GRPO seed 43 (step 150) · | 71.5 | 83.8 | 76.7 | 71.7 | 66.5 | 58.7 | 68.8 | 82.5 | 65.1 | 55.5 | 72.5 | -10.9 [-12.8, -9.0] |
| Original GRPO seed 44 (step 150) · | 70.5 | 83.1 | 75.5 | 70.5 | 65.6 | 57.5 | 69.1 | 81.4 | 62.7 | 55.3 | 71.0 | -11.9 [-14.0, -10.0] |
| Original GRPO from base (C, step 150) · | 70.4 | 84.1 | 75.5 | 70.1 | 64.4 | 58.0 | 68.5 | 80.9 | 63.5 | 54.8 | 70.0 | -12.0 [-13.9, -10.0] |
| Supervised two-stage LR, lexical + bge-m3 features | 68.3 | 68.7 | 68.2 | 68.2 | 68.2 | 68.2 | 61.3 | 82.2 | 62.8 | 56.8 | 78.0 | -14.1 [-17.9, -10.4] |
| Qwen2.5-1.5B-Instruct (base) | 65.9 | 80.3 | 70.8 | 66.3 | 60.1 | 52.0 | 62.5 | 76.6 | 60.0 | 48.9 | 64.5 | -16.5 [-18.7, -14.2] |
| Supervised two-stage LR, lexical features | 64.8 | 64.8 | 64.8 | 64.8 | 64.8 | 64.8 | 62.7 | 78.3 | 56.3 | 54.0 | 74.0 | -17.5 [-21.7, -13.6] |
| BM25 lexical routing | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 | 62.7 | 78.3 | 55.6 | 54.0 | 74.0 | -17.8 [-21.9, -13.9] |
| Keyword overlap routing | 56.9 | 61.5 | 59.6 | 55.3 | 53.9 | 54.2 | 54.2 | 63.4 | 53.0 | 46.9 | 59.5 | -25.5 [-29.6, -21.5] |
| Random (uniform over candidates + NO_CALL) | 8.1 | 20.2 | 12.6 | 5.0 | 1.7 | 1.2 | 7.2 | 9.5 | 8.2 | 5.9 | 8.0 | -74.2 [-77.2, -71.1] |
| Random (NO_CALL at the training prior) | 8.1 | 20.2 | 12.6 | 5.0 | 1.7 | 1.2 | 7.2 | 9.5 | 8.2 | 5.9 | 8.0 | -74.2 [-77.2, -71.1] |
