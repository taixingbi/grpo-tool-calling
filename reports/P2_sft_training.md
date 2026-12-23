# P2 · SFT training runs

All runs use the same setup:
- `configs/sft.yaml`; base model `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- LoRA r16 / α32 / dropout 0.05 on q, k, v, o, gate, up and down projections (18.46 M trainable parameters, 1.18%).
- AdamW, lr 1e-4, cosine schedule with 3% warmup, grad clip 1.0, bf16.
- Batch 1 × gradient accumulation 16; gradient checkpointing on; max_seq_length 2048.
- **Seed 42**, also the data seed.
- Assistant-only loss (`P2_loss_masking.md`), trained on hash-verified token ids.

Software on gpu-node-1 (`.venv-gpu`): torch 2.10.0+cu128, transformers 4.57.6, peft 0.17.1, accelerate 1.10.1; evaluation in vLLM 0.17.1. The lockfile is `requirements-gpu.lock`.

**Storage.** Checkpoints stay on gpu-node-1 under `~/grpo-tool-calling/ckpt/<run>/`: `adapter/` is 86 MB, `merged/` is a 2.9 GB bf16 copy for vLLM. They are not committed. The selected model is **E2**.

| Run | Data (manifest) | Train content sha256 | Steps / samples (epochs) | Train time | s/step | Mean loss | Max grad-norm | torch peak alloc / reserved | Adapter sha256 | Merged sha256 |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke | `p2_mix_smoke` (360 xLAM + 40 W2C) | `0dbc0772…` | 20 / 320 (0.80) | 150 s* | 7.5* | 0.093 | 0.54 | 11.2 / 23.1 GB | `65e22e7b…` | `bc2fd871…` |
| E1 | `p2_mix_E1` (5,000 xLAM) | `e3e3412a…` | 312 / 4,992 (1.0) | 1,078 s | 3.46 | 0.038 | 0.61 | 7.5 / 13.6 GB | `f87e5376…` | — |
| **E2** | `p2_mix_E2` (4,750 xLAM + 250 W2C) | `9ad4b8f2…` | 312 / 4,992 (1.0) | 1,074 s | 3.44 | 0.057 | 0.60 | 7.5 / 13.6 GB | `64afff5d…` | **`a682bfe9…`** |
| E3 | `p2_mix_E3` (4,500 + 500) | `0bad53f7…` | 312 / 4,992 (1.0) | 1,075 s | 3.45 | 0.073 | 0.85 | 7.5 / 18.5 GB | `549ecef4…` | — |
| E4 | `p2_mix_E4` (4,000 + 1,000) | `395dba8b…` | 312 / 4,992 (1.0) | 1,057 s | 3.39 | 0.105 | 1.69 | 7.5 / 16.2 GB | `82c69084…` | — |
| S20k | `p2_mix_S20k_r05` (19,000 + 1,000) | `50104e3a…` | 1,250 / 20,000 (1.0) | 4,155 s | 3.32 | 0.046 | 1.15 | 9.0 / 22.9 GB | `142edc9b…` | `253230c9…` |

\* The smoke run's time includes two eval passes at batch 4; its pure training rate was ~3.6 s/step. The "s/step" column for the other runs includes their eval passes too (3 for pilots, 5 plus one before training for S20k). Pure training ran at 3.0–3.1 s/step.

**Gradients.** All gradient norms were finite. Clipping at 1.0 was reached only occasionally, in E4 and S20k.

**Checkpoint identifiers and loading.** For every run except smoke, the 392 reloaded adapter tensors are bit-identical to the in-memory ones (max |Δ| = 0.0).

**Merge precision.** Merging into bf16 weights moves logits by up to 0.9–3.7 on a 2-row probe, with 97–99% argmax agreement against the unmerged adapter. This is bf16 rounding of W + BA.
- **Every reported number comes from the merged bf16 model**, the artifact vLLM serves; weight hashes are recorded in each run's `.meta.json`.
- Evaluating the unmerged adapter (vLLM `enable_lora`) could give slightly different numbers. It was not done.

## Validation losses (in-distribution, never trained on)

| Val set (rows) | Base (S20k pre-train eval) | E1 | E2 | E3 | E4 | S20k, step 250 → 1,250 |
|---|---|---|---|---|---|---|
| xLAM (200) | 0.045 | 0.031 | 0.032 | 0.032 | 0.033 | 0.032 → 0.027 |
| When2Call (200) | 1.428 | 1.615 | 0.613 | 0.554 | 0.511 | 0.606 → 0.501 |
| Glaive no-tool (200; other source) | 0.437 | 0.562 | 0.551 | 0.586 | 0.681 | 0.575 → 0.697 |
| xlam-irrelevance, synthetic templates (200) | 2.668 | 2.591 | 3.040 | 3.302 | 3.370 | 3.171 → 3.353 |
| Glaive general answers, no tools offered: forgetting probe (198) | 0.654 | — | — | — | — | 0.671 → 0.695 |

**Observations:**
- **No overfitting:** xLAM and When2Call val losses fall steadily through one pass of 20k rows.
- **Small style drift away from other sources.** Loss on Glaive no-tool replies and on the general-answer probe rises. The probe goes from 0.654 to 0.695 (+6%), a mild sign of drift in general assistant answers. Phase 2 has no capability benchmark outside tool use. That is a limitation; a general-capability check is recommended before deployment-style use.
- **Excessive no-tool behaviour** grows with the no-tool ratio (missing calls: E2 2.0%, E3 3.4%, E4 8.8% on dev). At 20k with 5%, the dev missing-call rate is 1.5%. On the holdout, E2's missing-call rate is 3.0%, against 2.0% for the base model.
- **Scaling 5k → 20k** changed dev accuracy by 0.0 pp (76.7% → 76.7%), so the full-pool run was not started (D-030). More xLAM data lowers in-distribution loss but does not move BFCL accuracy at this scale and data mix.

## Runtime planning, measured against estimates

| Stage | Estimated (from smoke) | Measured |
|---|---|---|
| Pilot, per run (312 steps) | ~19 min train + ~3 min evals | 17.6–18.0 min in total (training and 3 eval passes) |
| 20k (1,250 steps) | ~65 min + evals | 69.2 min (incl. 6 eval passes) |
| Full pool (3,606 steps) | ~3.1 h | not run |
