# UTRB-v1: joint routing (D-094)

UTRB-v1 (Paper 1 Unified Tool Routing Benchmark, development-era primary). Identical 2840 items (568 requests × K = 5, 10, 20, 50, 100), R_name prompt (LLMs) / the same candidates and scoring (retrieval routers), greedy decoding. Every row has COMPLETE predictions. **Single seed** per row (seeds 43 / 44 appear as their own rows; mean ± sd below). Development-era benchmark, not confirmatory.

Denominators: overall = 2840, no_call = 735, tool = 2105, k5 = 568, k10 = 568, k20 = 568, k50 = 568, k100 = 568, seen_tools = 670, unseen_tools = 645, held_out_families = 710, high_density = 456, unambiguous_high_density = 200.

| Method | Overall | NO_CALL | Correct tool | K=5 | K=10 | K=20 | K=50 | K=100 | Seen tools | Unseen tools | Held-out families | High density | Unambig. high density | Overall vs original SFT [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Uniform GRPO (N4, step 25) | 72.2 | 64.9 | 74.7 | 83.5 | 78.3 | 73.9 | 64.3 | 60.7 | 77.9 | 83.3 | 65.2 | 64.2 | 80.5 | +8.3 [+5.3, +11.3] |
| Label-anchoring GRPO (N4, step 25) | 72.2 | 64.8 | 74.7 | 83.8 | 77.8 | 72.7 | 64.6 | 61.8 | 77.9 | 83.3 | 65.3 | 65.1 | 82.0 | +8.3 [+5.3, +11.3] |
| Dynamic-sampling GRPO (N4, step 50) | 72.0 | 68.0 | 73.4 | 82.8 | 77.6 | 73.9 | 64.6 | 61.3 | 76.1 | 82.0 | 64.1 | 63.6 | 80.0 | +8.2 [+5.0, +11.3] |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 72.0 | 71.2 | 72.3 | 82.6 | 77.6 | 73.1 | 65.7 | 61.1 | 76.7 | 81.1 | 61.4 | 62.9 | 78.5 | +8.2 [+4.8, +11.4] |
| Calibrated hard-negative SFT (dev threshold on S1) | 71.9 | 71.2 | 72.2 | 82.6 | 77.3 | 73.2 | 65.5 | 60.9 | 76.1 | 81.2 | 61.4 | 62.5 | 78.0 | +8.1 [+4.7, +11.4] |
| Combined router: S-HN detector + original-SFT chooser | 71.7 | 71.2 | 71.9 | 82.0 | 77.5 | 72.5 | 64.6 | 61.8 | 75.1 | 81.5 | 60.7 † | 60.5 | 74.5 | +7.8 [+4.7, +11.0] |
| Hard-negative SFT (N3) | 71.6 | 73.5 | 70.9 | 82.4 | 77.1 | 71.8 | 65.8 | 60.7 | 74.0 | 80.0 | 61.0 | 60.1 | 75.0 | +7.8 [+4.4, +11.1] |
| Hard-negative SFT, merged (GRPO start) | 71.2 | 72.8 | 70.6 | 82.2 | 76.2 | 72.2 | 64.8 | 60.4 | 73.9 | 79.7 | 60.6 | 59.4 | 75.0 | +7.3 [+4.0, +10.7] |
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 69.4 | 7.8 | 90.9 | 72.2 | 71.7 | 68.7 | 67.6 | 66.7 | 88.7 | 95.2 | 89.4 | 85.8 | 97.5 | +5.5 [+3.4, +7.7] |
| Original SFT seed 44 · | 64.7 | 14.8 | 82.1 | 75.2 | 68.3 | 65.1 | 58.3 | 56.7 | 80.0 | 90.2 | 78.3 † | 70.0 | 86.0 | +0.9 [-0.1, +1.9] |
| Calibrated original SFT (dev threshold on S1) | 64.2 | 28.4 | 76.7 | 74.1 | 67.8 | 65.0 | 58.1 | 56.0 | 76.0 | 85.0 | 70.8 † | 64.9 | 82.5 | +0.3 [-1.2, +1.9] |
| SFT -> GRPO (D, step 50) | 64.1 | 14.3 | 81.5 | 74.1 | 67.4 | 64.3 | 58.1 | 56.7 | 80.5 | 90.8 | 75.3 † | 70.0 | 86.0 | +0.3 [-0.1, +0.7] |
| Filtered GRPO (D2, step 50) | 64.0 | 13.7 | 81.6 | 73.4 | 67.2 | 64.3 | 57.9 | 57.2 | 80.0 | 90.8 | 75.8 † | 70.0 | 85.0 | +0.2 [-0.2, +0.6] |
| Original SFT (seed 42) · | 63.8 | 13.1 | 81.6 | 73.4 | 67.2 | 63.9 | 57.6 | 57.0 | 80.3 | 90.8 | 75.5 † | 69.7 | 85.0 | reference |
| Original SFT seed 43 · | 63.7 | 14.3 | 81.0 | 72.2 | 68.7 | 65.0 | 57.6 | 55.3 | 80.2 | 89.8 | 74.8 † | 69.5 | 84.5 | -0.1 [-1.1, +0.9] |
| Qwen2.5-7B-Instruct (shared service) | 62.4 | 20.7 | 76.9 | 74.8 | 65.8 | 61.1 | 54.9 | 55.1 | 77.0 | 81.9 | 71.5 | 66.0 | 82.5 | -1.5 [-3.6, +0.6] |
| Matched-control SFT (N3) | 60.4 | 19.6 | 74.6 | 70.4 | 64.4 | 61.4 | 53.5 | 52.1 | 73.1 | 85.0 | 67.9 | 57.9 | 76.0 | -3.5 [-4.9, -1.9] |
| Curriculum SFT (N3) | 56.3 | 3.7 | 74.7 | 62.1 | 60.2 | 59.0 | 53.0 | 47.2 | 76.6 | 83.4 | 66.6 | 63.4 | 79.0 | -7.5 [-9.2, -5.8] |
| Extended GRPO (C, step 300) | 55.7 | 10.9 | 71.3 | 66.9 | 60.7 | 55.6 | 50.4 | 44.7 | 69.7 | 82.5 | 63.5 † | 55.5 | 72.0 | -8.2 [-9.7, -6.7] |
| Original GRPO seed 43 (step 150) · | 54.8 | 11.0 | 70.1 | 66.7 | 59.7 | 55.1 | 49.1 | 43.5 | 67.9 | 81.1 | 63.2 † | 54.4 | 70.5 | -9.0 [-10.6, -7.4] |
| Original GRPO seed 44 (step 150) · | 54.6 | 14.4 | 68.7 | 68.3 | 58.8 | 54.4 | 48.4 | 43.1 | 67.9 | 79.7 | 60.1 † | 54.4 | 69.5 | -9.2 [-10.9, -7.5] |
| Original GRPO from base (C, step 150) · | 54.0 | 10.5 | 69.2 | 66.5 | 57.9 | 54.6 | 48.2 | 42.6 | 67.5 | 79.5 | 62.2 † | 53.7 | 68.5 | -9.9 [-11.5, -8.2] |
| bge-m3 embedding routing | 53.8 | 5.2 | 70.7 | 58.3 | 55.1 | 53.2 | 51.6 | 50.7 | 64.5 | 80.2 | 69.3 | 57.0 | 71.5 | -10.1 [-13.1, -7.0] |
| Supervised two-stage LR, lexical + bge-m3 features | 50.6 | 0.0 | 68.3 | 50.9 | 50.5 | 50.5 | 50.5 | 50.5 | 61.3 | 82.2 | 62.8 † | 56.8 | 78.0 | -13.2 [-16.3, -10.2] |
| Qwen2.5-1.5B-Instruct (base) | 50.4 | 14.0 | 63.0 | 64.1 | 54.6 | 50.5 | 44.9 | 37.7 | 59.9 | 73.2 | 57.5 | 48.0 | 62.5 | -13.5 [-15.6, -11.4] |
| Supervised two-stage LR, lexical features | 48.1 | 0.0 | 64.8 | 48.1 | 48.1 | 48.1 | 48.1 | 48.1 | 62.7 | 78.3 | 56.3 † | 54.0 | 74.0 | -15.8 [-18.9, -12.6] |
| BM25 lexical routing | 47.9 | 0.0 | 64.6 | 47.9 | 47.9 | 47.9 | 47.9 | 47.9 | 62.7 | 78.3 | 55.6 | 54.0 | 74.0 | -15.9 [-19.1, -12.8] |
| Keyword overlap routing | 42.2 | 0.0 | 56.9 | 45.6 | 44.2 | 41.0 | 40.0 | 40.1 | 54.2 | 63.4 | 53.0 | 46.9 | 59.5 | -21.6 [-24.6, -18.6] |
| Random (NO_CALL at the training prior) | 11.9 | 28.3 | 6.2 | 19.7 | 12.0 | 11.4 | 10.0 | 6.5 | 5.7 | 6.2 | 7.2 † | 4.0 | 2.5 | -51.9 [-56.0, -47.8] |
| Random (uniform over candidates + NO_CALL) | 6.9 | 6.3 | 7.1 | 18.8 | 8.6 | 4.2 | 1.6 | 1.2 | 7.5 | 7.3 | 6.3 | 4.0 | 3.0 | -56.9 [-60.4, -53.4] |

† training data contains the held-out-family tools: not a held-out measurement. · one of three seeds.
Overall and K columns: correct tool or correct NO_CALL / all items (at that K). Seen / unseen / held-out / density columns: correct-tool rate on tool items (a missed call counts as wrong). Unambiguous high density: high density and neither N2-flagged nor lexically ambiguous (supplementary annotation, `manifests/utrb_v1_supplementary.json`). Kimi: API failures would count as invalid (none occurred).

## Error rates and call decision

| Method | Unnecessary call | Missed call | Wrong tool | Invalid | Call precision | Call recall | Call AUROC (S1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform GRPO (N4, step 25) | 35.0 | 13.2 | 11.6 | 0.4 | 87.6 | 86.3 | 0.859 |
| Label-anchoring GRPO (N4, step 25) | 35.1 | 12.9 | 11.7 | 0.5 | 87.6 | 86.5 | 0.859 |
| Dynamic-sampling GRPO (N4, step 50) | 31.8 | 15.3 | 10.8 | 0.3 | 88.3 | 84.3 | 0.862 |
| Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair) | 28.8 | 15.5 | 12.2 | 0.0 | 89.3 | 84.5 | — |
| Calibrated hard-negative SFT (dev threshold on S1) | 28.8 | 15.5 | 12.3 | 0.0 | 89.3 | 84.5 | — |
| Combined router: S-HN detector + original-SFT chooser | 28.8 | 15.5 | 12.6 | 0.0 | 89.3 | 84.5 | — |
| Hard-negative SFT (N3) | 26.4 | 18.7 | 10.0 | 0.3 | 89.8 | 81.0 | 0.866 |
| Hard-negative SFT, merged (GRPO start) | 27.1 | 19.2 | 9.8 | 0.3 | 89.5 | 80.4 | 0.862 |
| Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1) | 92.2 | 0.1 | 9.0 | 0.0 | 75.6 | 99.9 | — |
| Original SFT seed 44 | 84.9 | 1.7 | 15.5 | 0.5 | 76.7 | 97.7 | 0.697 |
| Calibrated original SFT (dev threshold on S1) | 71.6 | 11.1 | 12.2 | 0.0 | 78.1 | 88.9 | — |
| SFT -> GRPO (D, step 50) | 85.6 | 2.3 | 15.7 | 0.4 | 76.5 | 97.2 | 0.655 |
| Filtered GRPO (D2, step 50) | 86.1 | 2.2 | 15.6 | 0.5 | 76.4 | 97.2 | 0.650 |
| Original SFT (seed 42) | 86.8 | 1.9 | 16.0 | 0.5 | 76.3 | 97.6 | 0.652 |
| Original SFT seed 43 | 85.3 | 2.8 | 15.6 | 0.5 | 76.4 | 96.6 | 0.655 |
| Qwen2.5-7B-Instruct (shared service) | 78.6 | 4.9 | 17.5 | 0.7 | 77.5 | 94.4 | 0.668 |
| Matched-control SFT (N3) | 80.0 | 11.3 | 13.3 | 0.6 | 75.9 | 87.9 | 0.603 |
| Curriculum SFT (N3) | 95.2 | 2.6 | 21.9 | 0.9 | 74.4 | 96.6 | 0.445 |
| Extended GRPO (C, step 300) | 84.2 | 2.8 | 24.0 | 2.7 | 76.4 | 95.3 | 0.613 |
| Original GRPO seed 43 (step 150) | 84.9 | 3.5 | 24.5 | 2.4 | 76.2 | 94.6 | 0.616 |
| Original GRPO seed 44 (step 150) | 79.9 | 4.5 | 24.7 | 3.1 | 77.0 | 93.3 | 0.617 |
| Original GRPO from base (C, step 150) | 82.3 | 2.5 | 25.8 | 3.7 | 76.8 | 95.0 | 0.626 |
| bge-m3 embedding routing | 94.8 | 4.1 | 25.1 | 0.0 | 74.3 | 95.9 | — |
| Supervised two-stage LR, lexical + bge-m3 features | 100.0 | 0.0 | 31.7 | 0.0 | 74.1 | 100.0 | — |
| Qwen2.5-1.5B-Instruct (base) | 73.6 | 5.6 | 28.2 | 5.6 | 78.0 | 91.2 | 0.591 |
| Supervised two-stage LR, lexical features | 100.0 | 0.0 | 35.1 | 0.0 | 74.1 | 100.0 | — |
| BM25 lexical routing | 100.0 | 0.0 | 35.4 | 0.0 | 74.1 | 100.0 | — |
| Keyword overlap routing | 100.0 | 0.0 | 43.1 | 0.0 | 74.1 | 100.0 | — |
| Random (NO_CALL at the training prior) | 71.7 | 27.6 | 66.2 | 0.0 | 74.3 | 72.4 | — |
| Random (uniform over candidates + NO_CALL) | 93.7 | 7.5 | 85.4 | 0.0 | 73.9 | 92.5 | — |

Unnecessary call / NO_CALL items; missed and wrong / tool items; invalid / all items; call precision = called tool items / all called items; recall = called tool items / tool items. Call AUROC: first-token S1 (local LLMs only; not available for Kimi, CPU routers or derived methods).
