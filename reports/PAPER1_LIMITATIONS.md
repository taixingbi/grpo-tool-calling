> **Naming (D-072):** "Paper 1" in this document means the work now called the **Baseline** (tool-routing baseline; complete). It is preparatory work, not a standalone paper. The current Paper 1 is post-training: [paper1-post-training/](../paper1-post-training).

# Paper 1 — Limitations (as of P1-E, D-071)

## Labels and evaluation data

1. **No human annotation.**
   - **Where labels come from:** source datasets, or automatic rules (potential-satisfier check, checked gold removal, description-overlap equivalence).
   - **What exists:** a 150-item stratified audit packet, prepared but not labelled.
   - **Affected findings:** those resting on checked gold-removal NO_CALL (100 of 401 confirm core NO_CALL items), `nc_near_miss`, `equiv` and `lex_trap` are provisional.
   - **Model-agreement screen:** flags 1.7% of core items (mostly the BFCL / When2Call family track) for review.
2. **The lexical shortcut remains.**
   - **Size:** in the fresh sets the gold is BM25's top-1 for 91–99% of std / similar / lex_trap / scale tool items.
   - **Cause:** the label-safety rule removes lexically competitive distractors. The intended "lexical trap" track failed.
   - **Real lexical difficulty exists only in:** the cross-domain set (BM25 top-1 50–55%), `lex_low` (74–78%) and a BM25-defined stratum (257 items).
3. **Narrow public tool universe.**
   - xLAM-derived rows are about 75% of the confirm set.
   - The family track is BFCL / When2Call-test only. The project's environment rows had to be excluded to keep the Paper 2 reservation intact.
4. **Small, single-author synthetic cross-domain set.**
   - 200 confirm items, 4 domains, one author's phrasing (95% CIs ≈ ±6 pp). Requests are cleaner than real traffic.
   - It is not evidence about enterprise registries, and no such claim is made.
5. **Pretraining exposure is unknown.** The frozen Qwen2.5 models may have seen xLAM, BFCL or When2Call text. This affects the LLM methods, not the CPU baselines.
6. **A P1-B reservation leak, found in P1-E0.**
   - **What:** P1-B's family track exposed tool names from the Paper 2 group (664 confirm items).
   - **Consequence:** P1-B results stand, but Paper 2 must treat those names as exposed.

## Models and methods

7. **One model family:** Qwen2.5-1.5B / 7B-Instruct, frozen, greedy. The identifier, position and calibration mechanisms may differ for other families, whose chat templates were trained on different tool formats.
8. **First-token P(call)** is a proxy. For multi-token identifiers only the call / no-call split is exact.
9. **One gate family in the hybrid search** (BM25 score and margin, plus 1.5B confidence). No NO_CALL-safe gate was searched, and the configuration space (42,720 settings) invites dev over-fitting.
   - **Core composite:** the dev → confirm drop is 2.2 pp for H_acc.
   - **Per-size scale hybrids:** fitted on 100 items each, they dropped 5–9 pp.
10. **Highlighted after confirm:** the ungated "BM25 top-3 → 7B" pipeline is reported prominently after seeing confirm. Dev agrees, but it was not a gated selection.

## Protocol

11. **Collection order:** confirm outputs were collected before the freeze, in the same GPU window as dev, and sealed by hash. The guarantee rests on the hash check and the analysis guard, not on separate collection.
12. **Gates failed narrowly and are reported as failed:**
    - G1 failed by 0.2 pp on correct-tool preservation;
    - G3 failed on NO_CALL;
    - no gate was relaxed.
13. **No multiplicity adjustment** across the three gate families. Within families, many secondary comparisons are descriptive.

## Efficiency measurements

14. **Latency is composed,** not measured end to end:
    - CPU retrieval plus single-stream LLM latency samples;
    - no queueing or concurrency modelling;
    - two-request methods estimated at 1.1×.
15. **Native-format latencies include argument generation** (≈ 45 tokens). The early-stop figure is a linear-fit estimate.
16. **The 7B ran on a shared production-like service** with external load, both for latency and for its throughput-derived cost (an upper bound for a dedicated server).
17. **Dollar costs are illustrative** ($0.30 per GPU-hour, $0.04 per vCPU-hour). CPU costs are included and are not zero (CPU embedding retrieval costs more per request than a 1.5B GPU call).

## Scope

18. **Routing accuracy is not end-to-end agent accuracy.** Arguments, execution, multi-step plans and answers are out of scope, and no tool was executed.
19. **Training-based routers** (Paper 2) and online learning (Paper 3) are not studied. The only trained component is the CPU supervised LR reference (P1-B training split).
