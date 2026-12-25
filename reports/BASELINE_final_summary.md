# Baseline — final summary (Tool Routing Baseline; formerly "Paper 1")

**Status:** complete (D-071, D-072). It is preparatory work for Paper 1 (post-training), not a standalone paper. It is not extended further.

**Task:** request + candidate tools → exactly `NO_CALL` or one candidate Tool ID.

## What exists

| Topic | Contents | Reports |
|---|---|---|
| Data | about 53k usable single-decision items from xLAM, xLAM-irrelevance, When2Call, Glaive, BFCL and the project environment; a registry of 6,444 tools; licences CC-BY-4.0 / Apache-2.0 | P1-A |
| Benchmarks | P1-B (inspected; now a regression set) and P1-E (fresh, sealed, analysed once) | P1-B, P1-E0 |
| Methods | random, keyword, BM25, bge-m3, supervised LR, frozen Qwen2.5-1.5B / 7B under eight prompt interfaces; NO_CALL calibration; position study; retrieval and hybrid cascades; cross-domain set | P1-C, P1-D, P1-E1 to E5 |

## Main results (P1-E confirm core composite, 1,491 requests, K = 10)

| Router | Joint accuracy | NO_CALL |
|---|---:|---:|
| BM25 → 1.5B → 7B hybrid | 89.6 | 75.8 |
| BM25 top-3 → 7B | 88.5 | 87.5 |
| frozen 7B | 85.9 | 88.0 |
| 1.5B native + NO_CALL, calibrated | 83.4 | 67.1 |
| BM25 | 79.3 | 60.4 |
| 1.5B native, greedy | 76.8 | 33.9 |
| 1.5B routing prompt, greedy | 68.3 | 35.7 |

**Findings carried into Paper 1:**
1. **The frozen 1.5B's weakness is NO_CALL** (over-calling), with tool selection secondary. This is the main target for post-training.
2. **Opaque Tool IDs hurt a frozen 1.5B** (−10.7 pp vs tool names) and cause a 42-pp last-position collapse. Paper 1 must separate training gains from representation gains.
3. **The lexical shortcut is strong** in public data (BM25 top-1 equals the gold on 91–99% of standard items). Paper 1 needs a lexically hard evaluation split.
4. **The Paper 2-reserved tool partition was partially exposed** in Baseline evaluation (D-069). Paper 1 rebuilds its partition (D-073).
5. **No human labels exist.** NO_CALL labels from checked gold removal are provisional.

**Gates:** G1 failed by 0.2 pp, G2 passed, G3 failed on NO_CALL.

**GPU:** 3 windows, total downtime 5,329 s. No training was run in the Baseline.
