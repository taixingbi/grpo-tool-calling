# P1-E5 — Cross-domain generalization

**Set:** the authored synthetic cross-domain set ([P1E_evaluation_independence.md](P1E_evaluation_independence.md) §6).
- **Confirm domains:** cloud monitoring, document retrieval, customer support, data analytics.
- **Size:** 200 items, 160 tool + 40 NO_CALL, K = 10 (8 in-domain tools with deliberate near-duplicates + 2 public tools).
- **Phrasing:** per tool, 2 lexical + 3 paraphrased requests.
- **No tuning:** no threshold or selection used any cross-domain item. The dev domains (calendar, inventory) were sanity checks only.

**Numbers:** [`results/P1E_comparison.json`](../results/P1E_comparison.json) → `confirm.E5`.

## 1. Confirm results

| Router | Cross-domain joint | NO_CALL | Correct tool | Lexical requests | Paraphrased requests | Core composite | Δ vs core |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 (CPU) | 51.5 | 60.0 | 49.4 | 98.4 | **16.7** | 79.3 | **−27.8** |
| bge-m3 (CPU) | 55.0 | 30.0 | 61.3 | 96.9 | 37.5 | 73.8 | −18.8 |
| supervised LR + embedding (CPU, trained on P1-B train) | 55.5 | 75.0 | 50.6 | 98.4 | 18.8 | 81.7 | −26.2 |
| 1.5B routing, greedy | 71.0 | 57.5 | 74.4 | 92.2 | 62.5 | 68.3 | +2.7 |
| 1.5B routing with names, greedy | 77.5 | 90.0 | 74.4 | 100 | 57.3 | 79.1 | −1.6 |
| 1.5B native, greedy | 67.5 | 47.5 | 72.5 | 100 | 54.2 | 76.8 | −9.3 |
| 1.5B native + NO_CALL, threshold (P1-E1 selected) | 76.5 | 92.5 | 72.5 | 96.9 | 56.3 | 83.4 | −6.9 |
| H_acc hybrid (P1-E4) | 81.5 | 80.0 | 81.9 | — | — | 89.6 | −8.1 |
| **frozen 7B, routing** | **82.0** | **100** | **77.5** | 89.1 | **69.8** | 85.9 | **−3.9** |

**Per domain** (joint accuracy):

| Router | Cloud monitoring | Document retrieval | Customer support | Data analytics |
|---|---:|---:|---:|---:|
| BM25 | 52 | 44 | 48 | 62 |
| 1.5B selected | 72 | 74 | 76 | 84 |
| 7B | 76 | 88 | 78 | 86 |

**Dev domains**, for consistency: BM25 45%, selected 1.5B 70%, 7B 80%.

## 2. Separating the unseen dimensions (confirm)

| Dimension | Operationalisation | BM25 | 1.5B native greedy | 1.5B selected | 7B |
|---|---|---:|---:|---:|---:|
| Unseen Tool IDs | every item gets fresh random IDs; there is no "seen ID" condition | — | — | — | — |
| Unseen tool names (same universe) | std track, gold in the seen vs unseen tool-name group | 94.3 / 91.3 | 96.3 / 97.0 | 92.3 / 92.7 | 88.0 / 90.7 |
| Unseen request families | family track (BFCL, When2Call-test) | 61.9 | 71.4 | 71.0 | 74.9 |
| Unseen functionality | cross-domain tool items whose tool has no registry counterpart (n = 150; the other 10 are too few) | 49.3 | 72.0 | 75.3 | 78.7 |
| Unseen domains | cross-domain set | 51.5 | 67.5 | 76.5 | 82.0 |

**Unseen names don't matter:** for these zero-shot routers seen and unseen names are indistinguishable (within ±3 pp). "Seen" only means "in the supervised training split", which none of them uses.

**Unseen families and unseen domains cost a lot:** 7B −11 / −4 pp vs core; BM25 −17 / −28 pp.

## 3. Interpretation

1. **Lexical methods do not transfer to new phrasing.** BM25 solves 98% of lexically phrased cross-domain requests and 17% of paraphrases. The supervised reference trained on P1-B behaves the same, so training on the public tool universe did not buy semantic transfer.
2. **LLM routers degrade much less.** The 7B loses 3.9 pp; the best 1.5B variants lose 2–7 pp. On paraphrases the 7B (70%) leads the 1.5B (54–63%). The overall 7B vs selected-1.5B cross-domain gap (+5.5 pp [−1.0, +12.5]) is not significant at n = 200.
3. **The ranking of methods changes off-distribution.**
   - **BM25 vs the 1.5B:** BM25 beats or matches several 1.5B variants on the core composite, but is 16–26 pp behind them cross-domain (paired: 1.5B selected +25.0 [+18.0, +32.0], native greedy +16.0 [+8.5, +23.5]; 7B +30.5 [+23.0, +38.5]).
   - **H_acc vs the 7B:** the H_acc hybrid's advantage over the 7B on the core composite disappears cross-domain (81.5 vs 82.0). It relies on BM25's direct path, which is only reliable when wording overlaps.
4. **NO_CALL on authored in-domain requests is easier than on public datasets** for the LLMs: 7B 100%, selected 1.5B 92.5%. The authored NO_CALL requests are clearly out of scope.

## 4. Answer

**Does routing generalize to genuinely different tool domains?**
- **LLM routers partly:** the frozen 7B −3.9 pp, and the best 1.5B variants within 2–7 pp of their core accuracy.
- **Lexical and supervised CPU routers do not** (−19 to −28 pp, driven by paraphrased requests).

**What this does not establish:**
- **Single author, narrow scope:** the set is synthetic, written by one author, 4 domains, 200 items (95% CIs ≈ ±6 pp).
- **Request style:** the requests are cleaner than real traffic.
- **No enterprise claim:** this is not evidence about private enterprise registries, which would differ in naming conventions, description quality and request style. No enterprise-generalization claim is made.
