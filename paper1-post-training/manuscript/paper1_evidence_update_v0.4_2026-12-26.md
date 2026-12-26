# Paper 1 — evidence update v0.4 (2026-12-26): final confirmation on confirm2

**Status:** a research evidence update, not a draft. v0.1, v0.2 and v0.3 are unchanged.
- **The confirmatory evidence** is the single, frozen evaluation of the sealed confirm2 set (609 eligible requests × 5 K). See the [results](../../reports/PT_final_confirmation_results.md) and the [freeze](../../results/PT_confirm2_freeze.json).
- **UTRB-v1 remains** the development-era primary benchmark.

## Confirmed (registered primary contrasts, Holm over five)

| Claim | confirm2 | Strength |
|---|---|---|
| SFT improves a 1.5B router over its base | +16.4 pp [+14.4, +18.4] | **Confirmed** |
| Hard-negative SFT (calibrated) beats original SFT (calibrated) | **−5.0 pp [−7.0, −3.0]**, the opposite direction | **Refuted.** The UTRB-v1 advantage was agreement with the N2 NO_CALL convention. |
| GRPO adds to its SFT start | +1.7 pp [+0.8, +2.6]; forced choice unchanged (call-decision shift) | Confirmed, small; not a discrimination gain |
| The post-trained 1.5B matches Qwen2.5-7B | +0.2 [−1.7, +2.1] | **No difference detected** (not an equivalence test) |
| The post-trained 1.5B matches Kimi K3.1 on joint routing | −1.1 [−3.1, +0.8] | **No difference detected**. Kimi's tool selection is much better (95.6 vs 88.0); its abstention is worse (70.5 vs 75.9). |

## Supported, descriptive (secondary)

- **Forced choice:** SFT-derived recipes are within ±0.5 pp of original SFT (89.1). GRPO from base is −6.8, the base model −9.6, bge-m3 −5.5. Discrimination comes from SFT, on both benchmarks.
- **Seed stability:** original SFT across 3 seeds gives overall 82.6 ± 0.6 and forced choice 89.2 ± 0.1. Original GRPO: 72.2 ± 2.1 overall, 82.7 ± 0.4 forced.
- **Calibration:** a dev-fitted call threshold on original SFT gives the best overall confirm2 accuracy (85.3). Not registered; descriptive.

## Framing for the manuscript

**An empirical, benchmarked study:**
- SFT supplies small-model tool-routing ability.
- Later recipes (hard negatives, curriculum, GRPO variants, combined routers) mostly move the call threshold. Their apparent gains depend on the NO_CALL distribution, and the clearest one reversed on an independent confirmation set.
- A post-trained 1.5B is statistically on par with a 7B and with a frontier model on joint routing at a fraction of the cost. The frontier model's remaining advantage is tool discrimination.

**Must NOT be claimed:**
- methodological novelty;
- that GRPO is universally ineffective;
- equivalence with the 7B or Kimi (only "no difference detected");
- causal density effects;
- validated labels;
- hardware-normalised efficiency;
- Kimi forced-choice results.
