# Paper 1 — UTRB-v1 failure analysis (D-094)

**Data:** `results/UTRB_failures.json` (`utrb_failures.py`), `results/UTRB_quality.json`, `results/UTRB_comparison.json`. Existing predictions only; lexical and embedding proxies, no annotation.

## 1. Wrong-tool picks are mostly near-duplicates, and mostly on flagged or ambiguous items

| Method | Wrong-tool items (of 2,105) | Wrong pick is a near-duplicate of the gold (cos ≥ 0.70) | Mean gold–pick cosine | Wrong picks on flagged or lexically ambiguous items |
|---|---:|---:|---:|---:|
| Kimi K3.1 | 189 | 72.5% | 0.737 | 73.5% |
| Hard-negative SFT | 211 | 68.2% | 0.723 | 64.0% |
| Anchoring GRPO | 247 | 65.6% | 0.718 | 66.8% |
| Original SFT | 337 | 57.0% | 0.705 | 61.7% |
| Qwen 7B | 369 | 62.6% | 0.714 | 57.5% |
| bge-m3 | 529 | 52.2% | 0.684 | 54.8% |
| Original GRPO | 543 | 60.6% | 0.712 | 54.7% |
| BM25 | 745 | 26.4% | 0.628 | 54.4% |

Flagged or lexically ambiguous items make up 30% of tool items (635 of 2,105: 465 flagged, 295 lexically ambiguous, overlapping).

**What this shows:**
- **The better the model, the more its remaining errors sit on near-duplicates** and on items whose labels are questionable. For Kimi, about 3 in 4 wrong picks are on such items.
- **BM25 fails differently:** its errors are lexical. N2 mined its distractors partly with the request's BM25 top tools, so BM25's argmax is the same distractor at every K. Its wrong-tool count is identical, 149, at each K.

## 2. Unnecessary calls: UTRB's NO_CALL items offer plausibly applicable tools

| Method | Unnecessary calls (of 735) | Request–chosen-tool cosine: unnecessary calls | Same, on correct calls (tool items) |
|---|---:|---:|---:|
| Kimi K3.1 | 678 | 0.607 | 0.610 |
| Original SFT | 638 | 0.604 | 0.617 |
| Original GRPO | 605 | 0.598 | 0.620 |
| Qwen 7B | 578 | 0.607 | 0.618 |
| Anchoring GRPO | 258 | 0.619 | 0.621 |
| Hard-negative SFT | 194 | 0.619 | 0.622 |

**On NO_CALL items, the tool a model calls is as close to the request as a correct tool is on tool items.**
- **Construction:** the N2 NO_CALL track was built from dataset-irrelevance rows *with plausible request-matched tools* and from gold-removed rows (D-085). Whether "no candidate applies" is the only correct answer is therefore uncertain for many items (limitation 19).
- **Who abstains:** only the arms trained on N2-constructed NO_CALL rows learned to abstain there (hard-negative SFT 73.5% NO_CALL).
- **Kimi agrees with the base models:** of the 540 NO_CALL items where hard-negative SFT abstains correctly, Kimi calls a tool on 484. On 193 more, both models call.
- **Consequence:** **NO_CALL accuracy on UTRB-v1 measures agreement with the N2 abstention convention as much as abstention ability.** Joint-routing rankings that mix NO_CALL and tool items inherit this.

## 3. Tool-selection complementarity (tool items, joint correct tool)

| Pair | Both correct | Kimi only | Small only | Neither | Kimi only, high density |
|---|---:|---:|---:|---:|---:|
| Kimi vs original SFT | 1,660 | 253 | 57 | 135 | 81 |
| Kimi vs anchoring GRPO | 1,525 | 388 | 48 | 144 | 108 |
| Kimi vs Qwen 7B | 1,576 | 337 | 43 | 149 | 99 |

- **Kimi's lead is nearly one-directional:** it fixes about 4–8× as many items as the small model fixes that Kimi misses.
- **A shared hard core remains:** about 135–149 items where neither gets the tool. These are concentrated on flagged or ambiguous items (§1).

## 4. Density and ambiguity (RQ6, first part)

**Within-K forced-choice association** (top vs bottom density tercile, item-weighted over K; `forced_density_association_within_k_pp`):

| Method | All tool items | Unflagged and not lexically ambiguous |
|---|---:|---:|
| Qwen 1.5B base | −25.3 | −10.6 |
| BM25 | −20.2 | −3.8 |
| Qwen 7B | −19.1 | −6.0 |
| Original SFT | −18.1 | −4.7 |
| Hard-negative SFT | −15.6 | −3.5 |
| Anchoring GRPO | −15.3 | −2.6 |

**Distractor density remains associated with errors after ambiguous items are excluded, but weakly:** −2.6 to −6 pp for trained models and the 7B, against −15 to −19 pp before exclusion. The bulk of the raw density effect co-occurs with questionable labels or requests.

Associational and single-seed. The 180-item human-validation packet is prepared but not annotated.

## 5. Scale (RQ4)

**Overall accuracy from K = 5 to 100** (UTRB-v1, same requests):

| Method | K = 5 | K = 100 | Drop (pp) |
|---|---:|---:|---:|
| Original SFT | 73.4 | 57.0 | 16.4 |
| Anchoring GRPO | 83.8 | 61.8 | 22.0 |
| Qwen 7B | 74.8 | 55.1 | 19.7 |
| Qwen 1.5B base | 64.1 | 37.7 | 26.4 |
| Kimi | 72.2 | 66.7 | 5.5 |
| bge-m3 | 58.3 | 50.7 | 7.6 |

**Forced choice** (trained 1.5B): about 90 at K = 5 → 73–76 at K = 100.

**Reading the scale results:**
- **Kimi:** it is the most K-robust LLM.
- **BM25:** it is flat by construction (§1).
