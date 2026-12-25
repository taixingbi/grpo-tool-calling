# P1-E1 — NO_CALL calibration of a frozen small router (no weight changes)

**Protocol:** D-069 / D-070. All thresholds and gates were fitted on P1-E **dev** only. **Confirm** was analysed once, after the freeze (`results/P1E_protocol_freeze.json`).

**Evaluation set:** the P1-E confirm **core composite**, 1,491 items (401 NO_CALL). Model: Qwen2.5-1.5B-Instruct (frozen, greedy).

**Numbers:** in [`results/P1E_comparison.json`](../results/P1E_comparison.json) → `confirm.E1`, `confirm.gates.G1`. Figure: [p1e_nocall_tradeoff.svg](figures/p1e_nocall_tradeoff.svg).

## 1. Methods compared (all inference-time)

| Family | Variants |
|---|---|
| Original interfaces | routing prompt with opaque IDs (`R_id`, the P1-C prompt); native Qwen tool-calling format (`N_name`) |
| Explicit NO_CALL prompting | `R_id_nc` (routing + "first decide whether any tool fits…"); `N_name_nc` (native + a system instruction to reply NO_CALL when no tool fits) |
| Constrained decoding | vLLM structured outputs restricted to the valid identifiers. The call / no-call decision comes from the first-token distribution (valid tokens only); the tool comes from the constrained choice |
| Output-probability threshold | P(call) = mass of the first-token tokens that start a tool call (routing: any identifier prefix; native: `<tool_call>`). The router calls the forced-choice tool if P(call) ≥ τ, τ fitted on dev. `thr_rc` = τ chosen subject to dev recall ≥ greedy recall − 3 pp |
| Retrieval-score thresholds | BM25 max score, bge-m3 max cosine, keyword overlap; each also with a top-1 − top-2 margin |
| Two-stage | a call / no-call gate (BM25, embedding, supervised-LR p_call, or a dev-fitted logistic gate over the LLM's P(call) plus BM25 / embedding maxima and margins), then the LLM's forced tool choice |

**Not assumed:** raw P(call) is not taken to be a calibrated probability. Calibration error is reported before and after a dev-fitted Platt recalibration.

## 2. Confirm results (core composite)

| Router (1.5B unless noted) | Joint | NO_CALL acc. | Call-on-NO_CALL | Recall (call when needed) | Correct tool (tool items) | Wrong tool |
|---|---:|---:|---:|---:|---:|---:|
| routing prompt, greedy (P1-C original) | 68.3 | 35.7 | 64.3 | 96.2 | 80.4 | 15.8 |
| routing prompt, P(call) threshold | 72.8 | 61.6 | 38.4 | 91.7 | 76.9 | 14.9 |
| routing + explicit NO_CALL, threshold | 73.6 | 65.8 | 34.2 | 91.6 | 76.5 | 15.1 |
| native format, greedy (P1-C original; **G1 baseline**) | 76.8 | 33.9 | 66.1 | 96.1 | 92.6 | 3.5 |
| native format, constrained | 77.4 | 40.6 | 59.4 | 95.2 | 90.9 | 4.3 |
| native format, P(call) threshold | 79.1 | 64.1 | 35.9 | 88.3 | 84.7 | 3.6 |
| native + explicit NO_CALL, greedy | 80.3 | 43.1 | 56.9 | 97.7 | 93.9 | 3.8 |
| **native + explicit NO_CALL, recall-constrained threshold (selected)** | **83.4** | **67.1** | **32.9** | **93.6** | **89.4** | **4.2** |
| two-stage: logistic gate → routing names (not selected) | 84.2 | 83.0 | 17.0 | 89.2 | 84.6 | 4.6 |
| BM25 max-score threshold (CPU) | 79.3 | 60.4 | 39.6 | 89.4 | 86.2 | 3.1 |
| bge-m3 cosine threshold (CPU) | 73.8 | 52.6 | 47.4 | 85.9 | 81.6 | 4.3 |
| supervised LR + embedding reference (CPU) | 81.7 | 58.1 | 41.9 | 92.6 | 90.4 | 2.2 |
| *frozen 7B, routing prompt, greedy (reference)* | *85.9* | *88.0* | *12.0* | *90.1* | *85.0* | *5.1* |

**Definitions:**
- **Call-on-NO_CALL:** 1 − NO_CALL accuracy, i.e. any output other than NO_CALL on a NO_CALL item, invalid outputs included.
- **Recall:** any tool called on a tool-required item.
- **Correct tool:** the right Tool ID on a tool-required item.
- **Precision of calls** (correct Tool ID among all calls) is in `results/P1E_comparison.json` (`tool_call_precision`).

## 3. Pre-registered gate G1 (selected method vs native greedy)

| Criterion | Target | Confirm | Verdict |
|---|---|---|---|
| (a) call-on-NO_CALL rate reduction | ≥ 15 pp, CI > 0 | −33.2 pp (NO_CALL accuracy +33.2 pp [+27.9, +38.2]) | pass |
| (b) joint accuracy gain | ≥ +3 pp, CI lower > 0 | +6.6 pp [+4.4, +8.7], McNemar p < 1e-6 | pass |
| (c) tool-call recall drop | ≤ 3 pp | 2.5 pp | pass |
| (d) correct-tool accuracy drop | ≤ 3 pp | **3.2 pp** (92.6 → 89.4) | **fail** |
| **G1 overall** | | | **FAIL** (on d, by 0.2 pp) |

- **Against the secondary baseline** (routing greedy, the P1-C prompt) every criterion passes: joint +15.0 pp [+12.5, +17.4], NO_CALL +31.4 pp, correct tool +9.0 pp.
- **Dev preview:** correct-tool drop 1.9 pp. Confirm is 1.3 pp worse than dev on this criterion.

## 4. Calibration

**P(call) as a probability that a tool is needed** (confirm core):

| Condition | ECE raw | ECE after dev Platt | Brier raw | Brier after Platt | AUROC P(call) |
|---|---:|---:|---:|---:|---:|
| routing (R_id) | 0.141 | 0.027 | 0.152 | 0.122 | 0.867 |
| routing names (R_name) | 0.085 | 0.038 | 0.129 | 0.122 | 0.859 |
| native (N_name) | 0.121 | 0.031 | 0.149 | 0.128 | 0.858 |
| native + NO_CALL instruction | 0.110 | 0.041 | 0.124 | 0.104 | 0.893 |

- **Raw P(call) is over-confident toward calling.** Mean P(call) on NO_CALL items is 0.50–0.60 (routing / native).
- **Calibration transfers:** a single Platt fit on dev reduces ECE about 4× on confirm.
- **Discrimination is similar across interfaces** (AUROC 0.85–0.89). The NO_CALL weakness is mostly a **biased decision point**, which a threshold can move, rather than missing information.
- **The dev threshold transfers:** on confirm, joint accuracy for native + NO_CALL peaks near τ = 0.9 (83.6%), close to the dev-fitted τ = 0.875.

## 5. Trade-off between unnecessary and missed calls

Moving τ trades NO_CALL accuracy against recall along a smooth curve (figure). For native + NO_CALL on confirm:

| τ | NO_CALL accuracy | Recall | Joint |
|---:|---:|---:|---:|
| 0.5 | 52.6% | 97.0% | 81.6% |
| 0.875 | 67.1% | 93.6% | 83.4% |
| 0.99 | 81.8% | 83.4% | 80.6% |

Calling less is not automatically better:
- **The BM25 threshold** has a similar NO_CALL accuracy (60.4%) but a lower recall (89.4%).
- **The two-stage logistic gate** reaches 83% NO_CALL accuracy, but its correct-tool accuracy falls to 84.6%.

**Where the gains come from** (per track):
- **NO_CALL gains are on both kinds of NO_CALL:** dataset-labelled irrelevance (26% → 72%) and checked gold-removal (37% → 83%).
- **The cost is on tool items:** std 96.7 → 92.5%, similar 90.5 → 86.5%.

## 6. Answers

**Can NO_CALL calibration substantially improve the frozen 1.5B router?**
- **Yes, substantially:**
  - **NO_CALL accuracy** roughly doubles (+33 pp);
  - **joint accuracy** rises by 6.6 pp over the stronger original interface and 15 pp over the P1-C routing prompt;
  - **Statistics:** both are statistically supported.
- **What it costs:** one extra prefix-cached request (the forced choice) and a dev-fitted threshold.

**Can calibration preserve correct tool selection?**
- **Nearly, but not within the pre-registered margin:** correct-tool accuracy falls 3.2 pp against a 3-pp limit.
- **G1 therefore fails as registered.**
- **No other method satisfies all four criteria on confirm either.** Methods that keep correct-tool accuracy (native + NO_CALL greedy, −0 pp) recover little NO_CALL. Methods that recover more NO_CALL (logistic gate) lose more tool accuracy.

**The calibrated 1.5B still trails the frozen 7B:**

| Measure | Calibrated 1.5B | 7B | Gap |
|---|---:|---:|---:|
| Joint accuracy | 83.4% | 85.9% | −2.5 pp |
| NO_CALL accuracy | 67.1% | 88.0% | −21 pp |
| Correct-tool accuracy | 89.4% | 85.0% | +4.4 pp |

## 7. Limitations

- **Provisional NO_CALL labels.** 100 of the 401 NO_CALL items are checked gold removals without human audit ([P1E_label_quality_audit.md](P1E_label_quality_audit.md)), so NO_CALL findings are provisional.
- **First-token probability.** P(call) is a first-token quantity; for opaque IDs every identifier shares its first token `t`, so this is exact for call vs no-call only.
- **Selection noise.** The selection was made among 49 dev configurations. The confirm drop from dev (87.0 → 83.4) is consistent with selection noise.
- **One model family.** Qwen2.5-1.5B only; other small models may behave differently.
