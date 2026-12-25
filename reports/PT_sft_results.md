# Paper 1 — SFT results (PT-D, arm B)

**Experiment:** `pt_w1_sft`; window 1 (D-074).

| Item | Record |
|---|---|
| Data | `pt_bench` v1 train_sft (8,000 rows, sha256 `7ddc29f4`), R_name representation (`sft_R_name.train.jsonl.gz`, sha256 `3c1928e0…`) |
| Config | [`pt_sft.yaml`](../paper1-post-training/configs/pt_sft.yaml): LoRA r = 16, α = 32, all linear layers; lr 1e-4 cosine; 500 steps × effective batch 16 (1 epoch) |
| Base | Qwen2.5-1.5B-Instruct @ 989aa79 |
| Trainer | `src/training/sft_train.py` (completion-only loss: the decision tokens plus `<|im_end|>`) |

**Reproduce:** `scripts/gpu/plans/pt_w1.plan`, job `pt_w1_sft`, then `pt_w1_serve_sft` + `pt_select.py --stage sft`.

## 1. Training

| Quantity | Value |
|---|---|
| Optimizer steps / samples | 500 / 8,000 (1.0 epoch) |
| Tokens processed | 3.01 M (supervised 30.6 k: only the decision tokens) |
| Wall time | 1,253 s (2.51 s / step) on one RTX 3090 |
| Peak GPU memory | 23.9 GB used (23.2 GB reserved by PyTorch) |
| GPU utilisation / temperature | 97% mean; 70.5 °C mean, 73 °C max |
| Energy | 117 Wh |
| Training loss | 0.22 → 0.01–0.06 (last steps); mean 0.052; all gradients finite |
| Dev validation loss (300 dev rows) | 0.089 (step 125) → 0.096 (250) → 0.079 (375) → 0.078 (500) |
| Reload check | adapter tensors identical after save / reload (max diff 0.0) |

## 2. Sanity checks

| Check | Result |
|---|---|
| Labels / masks | only the decision tokens are supervised, verified on the first 50 rows by the trainer and in `tests/test_pt.py` |
| Output format learned | dev invalid outputs 0.0–0.1% at every checkpoint (base 1.0%) |
| No "always call" collapse | dev NO_CALL accuracy 93.4–94.7% (base 74.9%) |
| No "always NO_CALL" collapse | dev correct-tool accuracy 93.2–95.9% (base 90.3%) |
| Evaluation on new checkpoints | all 4 checkpoints served as vLLM LoRA adapters and evaluated on dev |

## 3. Dev results (selection data)

**Primary composite** (seen + unseen + NO_CALL + family, dev):

| Checkpoint | Joint (all 837 dev) | Primary | NO_CALL | Correct tool | False-call rate | Missed call | Wrong tool | Hard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base (A) | 80.9 | 83.9 | 74.9 | 90.3 | 24.1 | 7.2 | 1.6 | 50.7 |
| step 125 | 91.9 | 93.6 | 93.7 | 93.4 | 6.0 | 5.9 | 0.7 | 74.7 |
| step 250 | 91.5 | 93.7 | 94.4 | 93.2 | 5.6 | 6.6 | 0.2 | 69.3 |
| step 375 | 92.5 | 94.5 | 94.7 | 94.4 | 5.3 | 5.4 | 0.2 | 72.0 |
| **step 500 (selected)** | **93.0** | **94.9** | 93.4 | 95.9 | 6.6 | 3.8 | 0.2 | 73.3 |
| frozen 7B (reference) | 92.0 | 94.1 | 93.1 | 94.8 | 6.9 | 4.5 | 0.7 | 70.7 |

**Selection:** step 500 by the pre-registered rule (highest dev joint).

**Learning vs formatting:** the gain is not formatting.
- **Invalid outputs** fall by only about 1 pp.
- **Calls are corrected:** false calls fall from 24% to 7% and missed calls from 7% to 4%.
- **The base calibrated at inference time** (dev-fitted P(call) threshold) gains only 0.2 pp, so SFT learns a decision the prompt-only calibration cannot reach.

## 4. Test results (primary composite, 2,000 items; analysed once after the freeze)

| | Base (A) | SFT (B) | Δ, 95% CI |
|---|---:|---:|---|
| Joint accuracy | 85.5 | **95.2** | **+9.75 [+8.25, +11.25]**, Holm p < 1e-6: **S1 PASS** |
| NO_CALL accuracy | 71.1 | 90.8 | +18.2 [+14.8, +21.8] (NO_CALL track) |
| Correct-tool accuracy | 92.9 | 97.5 | |
| Unseen tools | 92.0 | 97.7 | +5.67 [+3.50, +8.00] (S4 pass) |
| Unseen request families | 69.5 | 81.2 | +11.75 [+7.50, +16.00] (S4 pass) |
| Hard (provisional) | 60.8 | 72.0 | +11.25 [+6.75, +16.00] |
| Invalid outputs | 0.4 | 0.15 | |

**Comparisons:**
- **Vs the frozen 7B:** SFT is +1.55 pp [+0.55, +2.50] (descriptive).
- **Vs the base with a dev-fitted P(call) threshold:** SFT is +9.30 pp [+7.80, +10.80]. The gain is learned routing, not calibration.

Full comparison: [PT_comparison.md](PT_comparison.md).
