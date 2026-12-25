> **Naming (D-072):** "Paper 1" in this document means the work now called the **Baseline** (tool-routing baseline; complete). It is preparatory work, not a standalone paper. The current Paper 1 is post-training: [paper1-post-training/](../paper1-post-training).

# Paper 1 — Manuscript outline (draft)

**Working title:** *What makes a small LLM a good tool router? Identifiers, calibration, position and retrieval in zero-shot tool selection*

**Status:** CONDITIONAL GO for manuscript preparation (D-071). Claims marked † are provisional until the human label audit is done; claims marked ‡ are single-model-family until replication.

## Abstract (skeleton)

**Task:** a specialized tool router maps a user request plus a registry of tools (ID, name, description) to exactly one decision, `NO_CALL` or one Tool ID. It does not fill arguments or execute tools.

**Evaluation:** frozen open models (Qwen2.5-1.5B / 7B), BM25 and dense retrieval, on:
- a fresh, sealed benchmark: 1,491 core requests, plus registry sizes 5–100;
- an authored cross-domain set;
- a pre-registered protocol.

**Findings:**
1. **The native-format advantage of a small model is entirely an identifier effect.** Writing tool names instead of opaque IDs adds +10.7 pp; chat template and schema add nothing.‡
2. **Small-model over-calling is mostly a miscalibrated decision point.** A dev-fitted P(call) threshold doubles NO_CALL accuracy and adds +6.6 pp, at a 3.2-pp correct-tool cost.†‡
3. **A 42-pp last-position collapse** is specific to opaque IDs. Permutation voting removes it at 5× cost; name-based interfaces avoid it.‡
4. **A retrieval → gate → small-LLM → large-LLM cascade** beats the large model on joint accuracy (+3.8 pp) with 26% large-model use and about half the cost, but loses NO_CALL accuracy.†
5. **Retrieval before the LLM** keeps accuracy flat from 5 to 100 candidate tools.
6. **Lexical routers collapse on paraphrased cross-domain requests;** LLM routers degrade by 4–7 pp.

## 1. Introduction

- **Problem:** tool registries grow, and every agent turn starts with a routing decision (call or not, and which tool). Routing errors propagate.
- **Decoupling:** the router is a separate component (no arguments, no execution), which makes it measurable and cheap to swap.
- **Questions:** how good are frozen small and large LLMs and lexical baselines, why do interface choices matter, and how should a production router combine them?
- **Contributions:** benchmark and protocol; mechanism analysis (identifier, calibration, position); hybrid design and its trade-offs; cross-domain stress test.

## 2. Related work (to write)

- tool-use benchmarks (BFCL, When2Call, ToolBench / xLAM);
- tool retrieval;
- abstention and calibration in LLMs;
- position bias / order sensitivity in multiple-choice and list prompts;
- LLM cascades and routing between models.

## 3. Task and benchmark

- **Router contract and outcome taxonomy:** correct NO_CALL, correct tool, unnecessary call, missed call, wrong tool, invalid.
- **Sources:** xLAM, xLAM-irrelevance, When2Call, Glaive, BFCL. Tool-name groups: seen / unseen / Paper 2 reserved.
- **Fresh P1-E sets:**
  - construction;
  - the independence audit;
  - label rules (potential satisfiers, checked gold removal, multi-gold);
  - tracks;
  - sealing and freeze.
  - Sources: [P1E_evaluation_independence.md](P1E_evaluation_independence.md), [P1E_label_quality_audit.md](P1E_label_quality_audit.md).
- **Disclosure of the remaining lexical shortcut:** BM25 top-1 equals the gold on 91–99% of standard tool items; the lexically-hard stratum; the cross-domain set as the real semantic test.
- **Historical benchmark (P1-B) as a regression set.**

## 4. Methods

- **Baselines:** random, keyword, BM25, bge-m3, supervised LR.
- **Frozen LLM interfaces:** the eight conditions; greedy vs constrained decoding; first-token P(call).
- **Calibration and gating:** thresholds, Platt, two-stage gates.
- **Position study design:** 10 rotations; reversed; retrieval-ranked; voting.
- **Hybrid cascade:** BM25 gate, 1.5B confidence, 7B fallback; configuration search on dev.
- **Statistics:** paired cluster bootstrap, McNemar, Wilson; non-inferiority margins; pre-registered gates.

## 5. Results

| Subsection | Content | Source |
|---|---|---|
| 5.1 Overall comparison | headline table (final comparison §1) | |
| 5.2 Why native beats routing | identifier decomposition table; forced-choice accuracy; native + opaque IDs collapse | [P1E_native_format_analysis.md](P1E_native_format_analysis.md) |
| 5.3 NO_CALL calibration | trade-off curve figure; calibration table; G1 (failed by 0.2 pp on correct-tool preservation) | [P1E_nocall_calibration.md](P1E_nocall_calibration.md) |
| 5.4 Position | per-position figure; replication; voting; interface fix | [P1E_position_robustness.md](P1E_position_robustness.md) |
| 5.5 Hybrid routing and scale | cascade results; G3 (failed on NO_CALL); registry-size figure; Pareto frontiers | [P1E_hybrid_routing.md](P1E_hybrid_routing.md), [P1E_accuracy_cost_tradeoff.md](P1E_accuracy_cost_tradeoff.md) |
| 5.6 Cross-domain | lexical vs paraphrased; unseen dimensions table | [P1E_cross_domain_generalization.md](P1E_cross_domain_generalization.md) |

## 6. Discussion

- **Design recommendations for small routers:**
  - semantic identifiers mapped back to IDs;
  - constrained decoding;
  - a calibrated call threshold;
  - retrieval to k ≤ 5 first;
  - escalation on low confidence;
  - do not let a lexical direct path or an over-confident small model make NO_CALL decisions.
- **Why NO_CALL is the hard part:** the large model's advantage is almost entirely NO_CALL; tool selection is not the bottleneck.
- **What does not work:** position-neutral prompting, and retrieval-ranked ordering as a semantic aid.

## 7. Limitations and ethics

[PAPER1_LIMITATIONS.md](PAPER1_LIMITATIONS.md). No enterprise data; no executed tools; routing ≠ end-to-end agent quality.

## 8. Reproducibility

- **Released:**
  - code (`paper1-tool-routing/`);
  - manifests with hashes;
  - freeze record;
  - aggregate results (`results/P1E_comparison.json`);
  - figures (SVG, dependency-free).
- **Not released:** third-party datasets (regenerate from the sources); per-item model outputs.
- **Compute:** one RTX 3090; 2,218 s of GPU window for P1-E.

## Pending before submission

1. **Human audit** of the 150-item packet; re-score; update the † claims.
2. **Replication on a second open model family** (small and large, frozen) of the E1 / E2 / E3 core findings; update the ‡ claims.
3. **Optional:**
   - a human-verified lexically adversarial set;
   - a NO_CALL-safe gate pre-registered on fresh data;
   - end-to-end latency with early-stopped native generation.
