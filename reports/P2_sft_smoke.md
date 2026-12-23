# P2 · SFT smoke test (20 steps)

**Verdict: PASS.** Everything the brief asked the smoke test to validate works:
- training runs; losses and gradients behave;
- checkpoints save and load, and the merged checkpoint runs in vLLM;
- the model generates both tool calls and no-tool replies;
- the Phase 1 evaluator scores its output.

The run gave the per-step timing used to plan the pilot window.

**Run details:**
- Window 1, 2026-12-22, 20:22:43–20:27:23 EST.
- Config `configs/sft.yaml` at `max_steps: 20`.
- Data `smoke.train`: 360 xLAM + 40 When2Call rows, mixture sha `data/manifests/derived/p2_mix_smoke.json`.
- Outputs: `results/p2_runs/w1/`.

| Check | Result |
|---|---|
| Configuration | LoRA r16 / α32 / dropout 0.05 on all 7 linear projections; lr 1e-4, cosine, 3% warmup; batch 1 × accumulation 16 (effective 16, confirmed: epoch 0.8 = 320/400 rows); grad-ckpt on; bf16; seed 42; max_seq_length 2048 |
| Trainable parameters | 18,464,768 (1.18% of 1.56 B) |
| Training loss | 0.076 → 0.103 over steps 1–20 (range 0.014–0.203). xLAM targets are low-entropy |
| Gradient norm | 0.16–0.54, max 0.538, none non-finite; clipping at 1.0 never triggered |
| Validation loss (step 10 → 20) | xLAM 0.040 → 0.039; When2Call 1.018 → 0.945; Glaive no-tool 0.490 → 0.505; xlam-irrelevance 2.307 → 2.376 (templated text never trained on) |
| Runtime | 150 s in total. Training ~3.6 s per optimizer step (16 rows × ~540 tokens ≈ 2.4 k tokens/s); the rest is the 2 eval passes over 800 val rows. Model load < 1 s (warm cache); merge 1.7 s |
| GPU memory | Training ~11–12 GB used. **Peak 23.1 GB reserved** (11.2 GB allocated) **during eval at batch 4**: fp32 full-vocabulary logits. Eval batch then set to 1 |
| GPU utilisation | ~96% during training, so two concurrent runs would not speed things up |
| Checkpoint saving | Adapter (`adapter_model.safetensors`) and tokenizer saved; trainer checkpoints at steps 10 and 20 |
| Checkpoint loading | The reloaded adapter's logits differed from the in-memory model by up to 1.44 (98.0% argmax agreement). Cause: after training, accelerate leaves the in-memory model's forward wrapped in bf16 autocast, while the reloaded model runs LoRA in fp32. The fixed check, validated before the pilots, compares tensors directly: **392/392 adapter tensors bit-identical after reload**, logit diff 0.0 in fp32, and merged vs unmerged logits differ by at most 0.0005 with 100% argmax agreement |
| Merge for vLLM | `merge_and_unload` into a bf16 copy; loads in vLLM 0.17.1 in 12 s; weights sha `bc2fd871…` |
| Tool-call generation (HF, greedy) | 2/2 xLAM val prompts reproduce the target exactly, `<|im_end|>` included |
| No-tool generation | When2Call val: one appropriate clarification ("I need your current location's latitude…"). On the other, the model wrote the caption where the target refuses. That is arguably the better behaviour; see the data audit gap on direct answers |
| Phase 1 evaluator | The 300 dev completions score with the official BFCL checker and the custom scorer (no parse failures) |

## Smoke dev evaluation (300 frozen dev samples; not used for any decision)

| Metric | Base (E0, P1 run) | Smoke checkpoint |
|---|---|---|
| Official BFCL accuracy | 70.7% [65.3, 75.7] | 76.7% [72.0, 81.3] |
| Tool-required / no-tool accuracy | 73.7% / 64.2% | 71.7% / 87.4% |
| Invocation precision / recall | 0.857 / 0.990 | 0.940 / 0.922 |
| Tool selection / argument value accuracy | 93.7% / 82.3% | 88.3% / 83.6% |
| JSON / schema validity | 99.7% / 92.8% | 100% / 97.6% |
| Truncated (4,096 tokens) | 0 | 2 |

**Interpretation, for planning only.** Even 320 training samples move dev accuracy by +6 pp (McNemar p = 0.005), but almost all of the gain is fewer calls:
- unnecessary calls fall from 34 to 12;
- missing calls rise from 2 to 16;
- tool-required accuracy falls 2 pp.

**The two truncations are degenerate repetition loops:** a Korean answer repeating one clause, and a parallel call whose argument becomes `000…`. This is the brief's "changes the tendency to invoke tools" risk, and it is what the pilot transition analysis has to resolve.

## Timing estimate for the pilot

- 312 optimizer steps × ~3.7 s ≈ 19 min of training per experiment;
- plus 3 eval passes (~1 min each at batch 1);
- plus reload, merge and a dev generation (~1 min).

That is **about 24 min per experiment, ~100 min for E1–E4**, plus an E0 rerun. The window watchdog was set to 160 min.
