# Paper 1 / P1-C — Baseline routing results

**Benchmark:** frozen (D-066). **Results:** [`results/P1_routing_comparison.json`](../results/P1_routing_comparison.json) (`paper1-tool-routing/scripts/p1_compare.py`).

**Protocol:**
- Every tunable choice (NO_CALL thresholds; zero- vs few-shot) was fixed on **dev**; confirm was scored once.
- Headline numbers are on **confirm excluding the scale track** (4,100 distinct requests). The scale track is in [P1D_routing_robustness.md](P1D_routing_robustness.md).
- CIs are 95% Wilson intervals. Paired comparisons use the same items (bootstrap CI, McNemar).

## Methods

| Method | Type | Notes |
|---|---|---|
| random (uniform / prior-matched) | trivial | uniform over the candidates plus NO_CALL; prior variant uses the training NO_CALL rate |
| keyword | zero-shot, lexical | count of request content words in the tool name / description; NO_CALL threshold from dev |
| BM25 | zero-shot, lexical | document frequencies from the non-reserved tool registry; NO_CALL threshold from dev |
| embedding | zero-shot, dense | BAAI/bge-m3 (local, frozen) cosine between request and "name: description"; NO_CALL threshold from dev |
| supervised LR (+ emb) | **supervised reference** | two-stage logistic regression (candidate ranker + call gate) trained on the 8,400-item training split (seen tools only, K = 10) |
| Qwen2.5-1.5B-Instruct, routing prompt (zero / few) | zero-shot / 3-shot LLM | frozen; prompt asks for exactly one Tool ID or NO_CALL; greedy; ≤ 16 output tokens |
| Qwen2.5-1.5B-Instruct, native tool-calling format | zero-shot LLM, reference | candidates as native function definitions (no parameters); the called name maps to its Tool ID; generates a full call (about 48 output tokens) |
| Qwen2.5-7B-Instruct, routing prompt | zero-shot LLM, larger frozen model | the already-running shared service (read-only use); context 4,096 |
| E2 / T3s43, native and routing prompt | **historical references** | earlier SFT checkpoints of this project; **trained on most xLAM / When2Call-train requests used here** (contaminated on the xLAM-derived tracks) |

**Dev-based selections (D-066):**
- the routing prompt's zero-shot (dev 66.8%) is preferred over few-shot (dev 64.8%);
- BM25 is the best non-historical method on dev (79.6%).

## Results (confirm, excluding scale; n = 4,100: 2,952 tool / 1,148 NO_CALL)

| Method | Joint accuracy [95% CI] | NO_CALL accuracy | Tool selection (of tool items) | Call precision | Call recall | Wrong tool | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| random (uniform) | 17.4 [16.3, 18.6] | 22.0 | 15.6 | 13.7 | 83.9 | 68.3 | 0 |
| keyword | 70.9 [69.5, 72.3] | 82.4 | 66.4 | 80.9 | 75.3 | 8.8 | 0 |
| **BM25** | **77.5 [76.2, 78.7]** | 79.2 | 76.8 | 82.0 | 85.6 | 8.8 | 0 |
| embedding (bge-m3) | 71.9 [70.5, 73.3] | 66.2 | 74.2 | 78.0 | 81.9 | 7.8 | 0 |
| supervised LR + emb (reference) | 70.2 [68.8, 71.6] | 44.3 | 80.3 | 73.9 | 87.1 | 6.8 | 0 |
| Qwen-1.5B, routing prompt, zero-shot | 67.6 [66.2, 69.0] | 43.1 | 77.1 | 65.1 | 96.7 | 19.6 | 1.8 |
| Qwen-1.5B, routing prompt, 3-shot | 65.5 [64.0, 66.9] | 43.8 | 73.9 | 66.9 | 92.1 | 18.2 | 6.8 |
| Qwen-1.5B, native format (reference) | 76.4 [75.1, 77.7] | 44.1 | **89.0** | 80.0 | 96.4 | 7.4 | 5.1 |
| **Qwen-7B, routing prompt, zero-shot** | **83.4 [82.2, 84.5]** | **84.8** | 82.9 | 85.0 | 91.6 | 8.7 | 0.6 |
| *E2, native (historical, contaminated)* | *84.0 [82.8, 85.1]* | *70.1* | *89.4* | *84.6* | *96.0* | *6.6* | *1.5* |
| *T3s43, native (historical, contaminated)* | *84.0 [82.8, 85.0]* | *73.6* | *88.0* | *85.5* | *94.8* | *6.8* | *1.8* |

**Outcome counts** (mutually exclusive; confirm excluding scale):

| Method | correct NO_CALL | correct tool | unnecessary call | missed call | wrong tool | invalid |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 909 | 2,267 | 239 | 425 | 260 | 0 |
| embedding | 760 | 2,189 | 388 | 534 | 229 | 0 |
| Qwen-1.5B zero-shot | 495 | 2,277 | 644 | 32 | 577 | 75 |
| Qwen-1.5B native | 506 | 2,627 | 437 | 101 | 219 | 210 |
| Qwen-7B zero-shot | 973 | 2,446 | 175 | 226 | 257 | 23 |
| E2 native (hist.) | 805 | 2,638 | 285 | 116 | 196 | 60 |

## By track (confirm, joint accuracy)

| Method | seen (1,000) | unseen tool (1,000) | unseen family (1,500) | hard (600, tool only) |
|---|---:|---:|---:|---:|
| BM25 | **89.1** | **90.3** | 64.1 | 70.2 |
| embedding | 78.8 | 83.4 | 60.0 | 71.2 |
| keyword | 80.1 | 82.8 | 61.7 | 58.8 |
| supervised LR + emb | 88.8 | 91.9 | 43.3 | 70.7 |
| Qwen-1.5B zero-shot | 74.1 | 75.1 | 60.1 | 63.0 |
| Qwen-1.5B native | 76.3 | 79.4 | 73.9 | **77.8** |
| **Qwen-7B zero-shot** | **91.1** | **91.2** | **75.8** | 76.5 |
| *E2 native (hist.)* | *90.0* | *92.2* | *75.9* | *80.5* |
| *T3s43 native (hist.)* | *88.8* | *89.1* | *79.6* | *78.2* |

**Unseen family by source** (confirm):

| Source | BM25 | Qwen-1.5B zero | Qwen-1.5B native | Qwen-7B zero |
|---|---:|---:|---:|---:|
| BFCL non-live | 87.3 | 82.4 | 92.7 | 93.6 |
| BFCL live | 70.2 | 56.0 | 72.0 | 69.3 |
| When2Call test | 58.7 | 55.1 | 66.3 | 78.7 |
| synthetic environment | 34.0 | 38.7 | 60.7 | 49.0 |

## Paired comparisons vs BM25 (confirm excluding scale, same 4,100 items)

| Method | Δ joint (pp) [95% CI] | McNemar p |
|---|---|---:|
| keyword | −6.6 [−7.6, −5.5] | 5e-35 |
| embedding | −5.5 [−7.0, −4.1] | 1e-14 |
| supervised LR + emb | −7.2 [−8.5, −5.9] | 8e-28 |
| Qwen-1.5B zero-shot | −9.9 [−11.5, −8.2] | 5e-31 |
| Qwen-1.5B 3-shot | −12.0 [−13.7, −10.3] | 4e-43 |
| Qwen-1.5B native | −1.1 [−2.6, +0.5] | 0.21 (no detectable difference; not evidence of equivalence) |
| **Qwen-7B zero-shot** | **+5.9 [+4.6, +7.3]** | 2e-16 |
| *E2 native (hist.)* | *+6.5 [+5.1, +7.9]* | *2e-20* |

## Findings

0. **The frozen 7B router is the best uncontaminated method: 83.4% [82.2, 84.5]** (dev 83.3%), +5.9 pp over BM25. Its advantage is NO_CALL calibration: 84.8% NO_CALL accuracy against 43–44% for the 1.5B. Its tool selection (82.9%) is below the 1.5B native format (89.0%). It is the only uncontaminated LLM that beats BM25 on the lexical seen / unseen tracks (91%).
1. **BM25 is the strongest non-LLM and the best CPU method (77.5%).** The reason is the lexical regime of the standard tracks: with mostly unrelated candidates, the gold tool is usually the best lexical match (audit: 93–96%).
2. **The LLMs win where lexical cues fail:**
   - on the hard track (similar distractors) and the unseen-family track, the frozen 1.5B in its native format beats BM25 by +7.6 pp and +9.8 pp;
   - on synthetic-environment requests it reaches 60.7% vs 34.0%.
3. **The main error of the small LLM is NO_CALL, not tool choice.** The 1.5B over-calls in every format: NO_CALL accuracy is 43–44% and the false-positive call rate 38–56%. Missed calls are rare (1–3%). With the routing prompt, the 1.5B also picks the wrong tool on 19.6% of tool items, against 7.4% in the native format.
4. **The native tool-calling interface beats the bespoke routing prompt** for the same frozen 1.5B model: +8.8 pp joint, +11.9 pp tool selection. The model appears to select tools better in the format it was instruction-tuned on. The price is about 8× more output tokens (it writes arguments that the router discards) and about 2.4× lower throughput ([P1_production_efficiency.md](P1_production_efficiency.md)).
5. **Few-shot demonstrations hurt the 1.5B router** (−2.1 pp joint vs zero-shot) and raise invalid outputs (1.8% → 6.8%).
6. **The supervised reference does not generalize across candidate-set size.** It matches BM25 on in-distribution tracks (seen 88.8%, unseen-tool 91.9%, both K = 10 like its training split), but collapses on unseen families (43%) and at K ≥ 20, where it always answers NO_CALL. Its call gate learned K-dependent score levels.
7. **Historical SFT checkpoints (E2, T3s43) score highest (84%).** They were trained on most of the xLAM / When2Call requests in this benchmark, so this is contaminated evidence. On the unseen-family track, where contamination is smaller, they still lead (75.9 / 79.6% vs 73.9% for the base native format), although the P3 environment tasks were seen in Phase 4. This is a hypothesis for Paper 2 (does routing SFT help?), not a Paper 1 result.

## Limitations

- **Distribution dependence:** "best" depends on the track. No single headline should be read without the per-track table.
- **Thresholds:** NO_CALL thresholds were tuned on dev for the non-LLM routers only. The LLMs have no calibrated threshold, so their NO_CALL behaviour is the model's own.
- **One prompt** for the routing-prompt LLMs (no prompt search, by design). A different instruction could change the LLM numbers.
- **7B numbers** come from a shared production service with a 4,096-token context; all 8,000 prompts fit (0 skipped). The 7B few-shot and robustness suites were **not run**: the shared service ran at 99% utilization at about 8.7 requests/s, so they were stopped to limit the load on its other users.
