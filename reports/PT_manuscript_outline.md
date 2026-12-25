# Paper 1 manuscript outline — "Tool Routing Post-Training with SFT and GRPO"

**Status:** working outline (D-081). Bracketed items are **open**; every number cited is measured and traceable to a report.

## Working title

*Small, specialised tool routers: SFT matches a frontier LLM on standard routing at a fraction of the cost (and GRPO does not help)*

The title follows the paired Kimi result (D-082).

## 1. Introduction

**Task:** single-decision routing (NO_CALL or one tool). It is a high-frequency decision in agent stacks, where latency and cost matter.

**Questions:**
1. Have frontier models solved routing?
2. Can post-training make a 1.5B router competitive?
3. SFT vs GRPO?
4. Scalability with registry size?
5. Accuracy–latency–cost trade-offs?

## 2. Related work

Tool-use benchmarks (BFCL, When2Call, xLAM), tool retrieval, RL for LLMs (GRPO), distillation / small routers. *[to write]*

## 3. Benchmarks and protocol

**Benchmarks:**
- **Baseline P1-B:** 5,600 items; core plus scale K = 5–100.
- **Paper 1 partition:** an independent rebuild (D-073); dev; the opened test split; a fresh sealed confirm split (D-078).

**Integrity:** freezes, sealing, dev-only selection, the regression check, the overlap audits (PT_dataset_audit, PT-F2 audit).

**Disclosed weaknesses:**
- a lexical shortcut (BM25 is right on 94–98% of ordinary tool items);
- functional aliases;
- provisional labels (no human annotation).

## 4. Methods

**Arms:**
- frozen base;
- LoRA SFT;
- GRPO with a binary decision reward;
- SFT → GRPO;
- a filtered pool.

**References:** frozen Qwen2.5-7B, Kimi K3.1 (Bedrock), BM25, BGE-M3.

**Interfaces:** names vs Tool IDs (Baseline E2).

## 5. Results

| Section | Result | Source |
|---|---|---|
| 5.1 Frontier baseline | not solved | D-080 |
| 5.2 Main comparison | SFT 97.3 ± 0.5 > GRPO 94.4 ± 0.6 > base 90.2 (3 seeds, sealed confirm, Holm) | D-079 |
| 5.3 Compute matching | SFT wins at matched GPU time; inconclusive at equal prompts with 9.5× less compute | PT-R3 |
| 5.4 GRPO after SFT | equivalent within ±1 pp; reward-signal analysis (saturation, unlearnable all-wrong prompts) | PT-R6 |
| 5.5 Scalability | degradation with K, position collapse removed by SFT | PT-F2 |
| 5.6 Robustness | name masking, order, lexical-overlap removal | PT-F3 |
| 5.7 Paired frontier comparison | SFT ≈ Kimi on the primary composite (+0.2 [−0.7, +1.1]); SFT > Kimi on NO_CALL; Kimi ≫ SFT on hard (−13.9) | PT-F1 |
| 5.8 Accuracy–latency–cost and Pareto set | measured | PT-F4 |

## 6. Discussion

- **When SFT is enough:** labels reach the prompts GRPO never solves.
- **Why GRPO saturates.**
- **Retrieval for large registries.**
- **What a frontier model still does better:** large K.

## 7. Limitations

**Already established:**
- no human labels;
- two families planned, one evaluated;
- one GRPO recipe;
- a non-deterministic frontier model with estimated cost;
- a reused test split;
- the synthetic public registry;
- K ≤ 100;
- the confirm-split composition.

**From this round:** see [PT_limitations.md](PT_limitations.md).

## 8. Open before submission

1. ~~Paired Kimi K3.1 run~~ **done** (D-082). Optional: the name-interface Kimi scale run (estimate $10.60).
2. A decision on a targeted human audit (materials prepared).
3. Optionally a second model family (deferred) and retrieval-to-shortlist at K ≥ 50.
