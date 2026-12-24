# Paper 1 / P1-D — Routing robustness and scalability

**Inputs:** the frozen confirm set (D-066) and [`results/P1_routing_comparison.json`](../results/P1_routing_comparison.json).

**Variants** are generated deterministically from the same items (`paper1-tool-routing/routing/llm.py: variant`). Gold is re-derived from the gold tool's identity, so every comparison is **paired**: Δ = variant − default on identical items, with a bootstrap 95% CI.

## 1. Description quality, Tool-ID form, ordering

**Items:** 2,000 = confirm seen + unseen_tool, K = 10, 70% tool / 30% NO_CALL. **Model:** frozen Qwen2.5-1.5B-Instruct with the routing prompt.

| Variant | zero-shot joint | Δ vs default [95% CI] | 3-shot joint | Δ vs default [95% CI] |
|---|---:|---|---:|---|
| default (random ids, shuffled, full descriptions) | 74.4 | — | 71.6 | — |
| descriptions removed (names only) | 63.0 | **−11.4 [−13.5, −9.4]** | 61.0 | −10.7 [−12.7, −8.7] |
| descriptions truncated to 8 words | 69.7 | −4.8 [−6.4, −3.2] | 67.9 | −3.7 [−5.2, −2.3] |
| Tool ID = tool name ("semantic ids") | 83.8 | **+9.4 [+7.2, +11.7]** | 85.3 | +13.7 [+11.6, +15.9] |
| Tool ID = `tool_1 … tool_K` | 70.6 | −3.8 [−6.2, −1.5] | 77.5 | +5.9 [+4.0, +7.9] |
| gold tool listed **first** | 84.5 | **+10.1 [+8.7, +11.6]** | 84.3 | +12.7 [+11.2, +14.2] |
| gold tool listed **last** | 47.7 | **−26.7 [−28.9, −24.6]** | 38.9 | −32.7 [−35.1, −30.5] |

**Findings:**
- **Severe position bias.** Moving the gold tool from first to last place changes joint accuracy by **37 pp** (zero-shot) and 45 pp (3-shot). Wrong-tool picks are 31 of 1,400 tool items with the gold first, 178 in the default shuffled order and 493 with the gold last. Candidate order is a first-order factor for a small LLM router. Randomized ordering in the benchmark is therefore essential, and production registries should not rely on a fixed order.
- **Opaque random ids cost accuracy.** With the tool name as the id, accuracy rises by 9–14 pp: the model selects tools more reliably when the id is the name it reasons about. With the names shown separately, random ids add a copying step; invalid outputs fall from 2.1% (default) to 0.8%. But semantic ids also open a lexical shortcut and collisions between similarly named tools. The benchmark keeps random ids as the default for that reason.
- **Descriptions matter.** Without them, the 1.5B loses 11 pp. Truncating to 8 words already costs 4–5 pp.

## 2. Candidate-set size (scale track; nested sets)

300 base items (210 tool / 90 NO_CALL); each smaller set is a prefix of the larger one, so the curve is paired.

| Method | K = 5 | 10 | 20 | 50 | 100 | Δ 5 → 100 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 78.3 | 73.3 | 70.7 | 65.0 | 61.3 | −17.0 |
| embedding (bge-m3) | 69.0 | 62.0 | 57.7 | 53.0 | 49.0 | −20.0 |
| keyword | 69.0 | 63.3 | 59.0 | 52.0 | 48.3 | −20.7 |
| supervised LR + emb | 58.7 | 73.0 | 30.0 | 30.0 | 30.0 | collapses (always NO_CALL at K ≥ 20) |
| Qwen-1.5B routing prompt, zero-shot | 63.3 | 53.3 | 43.7 | 38.0 | 33.3 | **−30.0** |
| Qwen-1.5B routing prompt, 3-shot | 57.7 | 47.3 | 42.3 | 37.7 | 29.7 | −28.0 |
| Qwen-1.5B native format | 67.3 | 63.7 | 56.3 | 49.0 | 44.3 | −23.0 |
| *E2 native (historical)* | *79.3* | *74.0* | *70.3* | *62.7* | *57.3* | −22.0 |
| **Qwen-7B routing prompt, zero-shot** | **83.7** | **78.0** | 70.7 | **65.7** | **62.7** | −21.0 |

**Findings:**
- **Every router degrades with K.** The added distractors alternate most-similar and random validated tools.
- **The small LLM degrades fastest.** Its tool-selection accuracy falls from 69.5% to 26.2% (zero-shot). In the native format, NO_CALL accuracy collapses (24% → 7%) as more plausible tools appear.
- **BM25 degrades most gracefully,** and it costs nothing to run.

## 3. Retrieval-based candidate filtering

Filter the K = 100 scale items to the top-k candidates by BM25 or bge-m3 similarity, then route with the 1.5B LLM. Candidate recall is the share of tool items whose gold survives the filter. NO_CALL items keep NO_CALL as the correct label.

| Filter | Candidate recall | zero-shot joint | 3-shot joint |
|---|---:|---:|---:|
| none (K = 100) | 100% | 33.3 | 29.7 |
| BM25 top-10 | 89.5% | 41.0 | 43.0 |
| BM25 top-5 | 85.7% | 48.3 | 46.7 |
| embedding top-10 | 96.7% | 43.7 | 44.0 |
| **embedding top-5** | 92.9% | **52.7** | 49.3 |
| *(BM25 router alone at K = 100)* | — | *61.3* | — |
| **Qwen-7B zero-shot: none / BM25-5 / BM25-10 / emb-5 / emb-10** | — | **62.7 / 75.0 / 71.7 / 74.7 / 72.0** | — |
| *(LLM on the natural K = 5 set)* | — | *63.3* | — |

**Findings:**
- **Retrieval helps but does not recover the small-set accuracy.** Embedding top-5 gives +19.4 pp over routing all 100 candidates, keeping 93% recall. It still trails the LLM on an unfiltered K = 5 set (63.3%): the retrieved candidates are the most similar ones, so they are harder than a natural small registry.
- **BM25 alone beats retrieval + 1.5B LLM at K = 100** (61.3% vs 52.7%), **but retrieval + 7B beats both** (BM25 top-5 → 7B: 75.0%, +12.3 pp over 7B on all 100 candidates). A two-stage pipeline (lexical / embedding retrieval, then a small LLM) is not automatically better than a strong lexical router. Its value depends on the LLM's NO_CALL calibration, which is poor at this size.
- **Recall vs accuracy.** Embedding retrieval has higher candidate recall than BM25 at the same k (93–97% vs 86–90%), even though the embedding *router* is weaker than BM25. Dense similarity is better for recall than for the final decision.

## 4. Semantically similar distractors (hard track)

From [P1C_baseline_results.md](P1C_baseline_results.md):

| Method | standard tracks (seen / unseen) | hard track |
|---|---|---:|
| BM25 | 89.1 / 90.3 | 70.2 |
| Qwen-1.5B native | — | 77.8 |

Validated similar distractors remove most of BM25's lexical advantage, and the LLM's tool selection becomes competitive.

## Limitations

- **Robustness variants** (description, id, order) were run for the 1.5B routing-prompt router only. The 7B robustness suite was stopped to limit load on the shared service, and the native-format and historical models were not run.
- **Distractor validation** is heuristic (name and description similarity). Some "similar" distractors may be functionally equivalent, which would make the hard and scale tracks look harder than they are.
- **Scale-track size:** 300 base items, so per-K CIs are about ±5–6 pp. The nesting makes the K trend paired, but the absolute values are noisier than the main tracks.
