# P1-E — Final comparison and research decision (Paper 1: specialized tool routing)

**Protocol:**
- **D-069:** fresh, independent sets; confirm outputs sealed at collection.
- **D-070:** selection rules, thresholds, gates and statistics frozen on dev; freeze commit `18a8bad` before any confirm file was read.
- **D-071:** outcome.

**Integrity:** confirm was analysed once. The analysis verified every sealed file's sha256 and re-derived the frozen selections exactly (`frozen_selection_check`: hybrid ✓, parameters ✓).

**Data:** [`results/P1E_comparison.json`](../results/P1E_comparison.json) (aggregates only; no per-item outputs).

**Everything is inference-time** with frozen Qwen2.5-1.5B-Instruct / Qwen2.5-7B-Instruct, BM25 and bge-m3. No SFT, GRPO or online learning.

## 1. Headline table (P1-E confirm core composite, 1,491 requests, K = 10)

| Router | Joint | 95% CI | NO_CALL | Correct tool | Wrong tool | Cross-domain | Lexically-hard stratum | Illustrative $ / 1k |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BM25 (CPU) | 79.3 | [77.1, 81.3] | 60.4 | 86.2 | 3.1 | 51.5 | (0, by construction) | ≈ 0 |
| bge-m3 (CPU) | 73.8 | [71.5, 76.0] | 52.6 | 81.6 | 4.3 | 55.0 | 32.7 | 0.003 |
| 1.5B routing prompt, greedy (P1-C) | 68.3 | [65.9, 70.7] | 35.7 | 80.4 | 15.8 | 71.0 | 32.7 | 0.002 |
| 1.5B native format, greedy (P1-C) | 76.8 | [74.6, 78.9] | 33.9 | 92.6 | 3.5 | 67.5 | 38.9 | 0.003 |
| 1.5B routing with tool names, greedy | 79.1 | [76.9, 81.1] | 58.9 | 86.5 | 5.1 | 77.5 | 45.1 | 0.001 |
| **1.5B native + NO_CALL, calibrated (E1 selected)** | **83.4** | [81.4, 85.2] | 67.1 | 89.4 | 4.2 | 76.5 | 49.8 | 0.003 |
| frozen 7B, routing prompt (reference) | 85.9 | [84.0, 87.5] | **88.0** | 85.0 | 5.1 | **82.0** | **73.9** | 0.006 |
| BM25 top-3 → 7B (ungated) | 88.5 | [86.7, 90.0] | 87.5 | 88.8 | 1.7 | — | — | 0.004 |
| **Hybrid H_acc: BM25 → 1.5B → 7B (E4 selected)** | **89.6** | [88.0, 91.1] | 75.8 | **94.7** | 1.9 | 81.5 | — | 0.003 |

- **CIs** are Wilson intervals for single proportions; paired differences are in the sections below.
- **Lexically-hard stratum:** 257 confirm items (tool items whose gold is not BM25's top-1, plus NO_CALL items that pass the BM25 threshold). It is defined by BM25's errors and compares LLM methods only.
- **Historical P1-B regression:** the P1-C pipeline reproduces exactly on 600 P1-B confirm items (72.3% / 74.5%, identical accuracy; 97.8% / 98.8% identical decisions). The previously reported results are unchanged.

## 2. Pre-registered gates (confirm)

| Gate | Selected (dev rule) | Result | Verdict |
|---|---|---|---|
| **G1 NO_CALL calibration** vs 1.5B native greedy | native + NO_CALL instruction + recall-constrained P(call) threshold | (a) call-on-NO_CALL −33.2 pp ✓; (b) joint +6.6 [+4.4, +8.7] ✓; (c) recall −2.5 pp ✓; (d) correct tool **−3.2 pp** (limit 3) ✗ | **FAIL** (by 0.2 pp on d) |
| *G1 vs routing greedy (secondary)* | same | joint +15.0 [+12.5, +17.4]; NO_CALL +31.4; correct tool +9.0 | *all pass* |
| **G2 position** vs routing greedy | 5-permutation vote of the thresholded routing router | gap 42.0 → 0.8 pp (−98%, CI excludes 0) ✓; average tool accuracy +7.6 [+5.6, +9.6] ✓; cost 5 prompts (10 requests) per decision | **PASS** |
| **G3 hybrid** vs frozen 7B | H_acc | (a) +3.8 [+2.0, +5.4], superior ✓; (b) 7B use 25.9% ✓; (c) cost −55% ✓; (d) NO_CALL **75.8 vs 88.0** ✗; (e) cross-domain 81.5 vs 82.0 ✓ | **FAIL** (on d) |

The gates are not relaxed. Two of three registered gates fail on one criterion each.

## 3. Answers to the research questions

**1. Can NO_CALL calibration substantially improve the frozen 1.5B router?**
- **Yes:**
  - NO_CALL accuracy +33 pp and joint +6.6 pp over the stronger original interface (+15.0 pp over the P1-C routing prompt);
  - statistically supported;
  - no weight change: one prefix-cached extra request and a dev-fitted threshold;
  - raw P(call) is miscalibrated (ECE 0.11–0.14), and one dev Platt fit cuts ECE about 4× on confirm.
- **Not enough to match the 7B:** the calibrated 1.5B (83.4%) remains below the 7B (85.9%), mainly on NO_CALL (67 vs 88%).

**2. Can calibration preserve correct tool selection?**
- **Almost:** correct-tool accuracy falls 3.2 pp (92.6 → 89.4), just outside the registered 3-pp limit. G1 fails as registered.
- **The trade-off is real:** methods that recover more NO_CALL lose more tool accuracy, and methods that keep tool accuracy recover little NO_CALL ([P1E_nocall_calibration.md](P1E_nocall_calibration.md)).

**3. Why does the native tool-calling format outperform the routing prompt?**
- **The identifier explains it.** Writing the tool's *name* instead of an opaque random Tool ID accounts for the whole gain:
  - names alone in the routing prompt: +10.7 pp [+8.4, +13.0];
  - the native gain: +8.5 [+5.9, +10.8];
  - JSON schema: −1.1 (n.s.); chat template + `<tool_call>`: −1.2 (n.s.).
- **It is semantic selection, not output validity:** constrained to valid identifiers, selection accuracy is still 83.5% with IDs vs 92.9% with names.
- **Native with opaque IDs collapses** (−20.3 pp).
- **The native format is worse at NO_CALL,** not better: it hallucinates tool calls.

**4. Can position bias be reduced without excessive overhead?**
- **The bias** is a 42-pp collapse at the last position, specific to the opaque-ID interface. It replicates P1-D.
- **Permutation voting removes it** (gap 0.8 pp, +7.6 pp average) at 5× compute.
- **The cheaper fix is the name-based or native interface,** which is nearly position-invariant (gap 1.2 pp) at no extra calls but needs NO_CALL calibration.
- **Prompting does not help** (position-neutral instruction: gap 41 pp).
- **Retrieval-ranked ordering** adds nothing beyond moving the gold early.

**5. Can hybrid routing match the 7B baseline at lower cost?**
- **On joint accuracy, yes:**
  - the gated hybrid exceeds the 7B by +3.8 pp [+2.0, +5.4], using the 7B on 26% of requests at about 45% of its illustrative cost;
  - a BM25 → 1.5B hybrid with no 7B reaches parity (+0.1 [−2.1, +2.2]) at 23% of the cost.
- **Both lose NO_CALL accuracy** (−12 to −18 pp), so the registered gate fails.
- **Large registries:** a simple BM25 top-3 → 7B pipeline stays at 92–95% at K = 100 (full-set 7B 75.5%) for constant cost.

**6. Does routing generalize to genuinely different tool domains?**
- **LLM routers partly:** 7B −3.9 pp; the best 1.5B variants −2 to −7 pp vs core.
- **Lexical and supervised CPU routers do not** (−19 to −28 pp; 17% on paraphrased requests for BM25).
- **Evidence is limited:** synthetic, single-author set (200 items). No enterprise claim.

**7. Which findings are statistically supported?** Supported means the paired CI excludes 0, and every one also holds on dev:
- calibration's NO_CALL and joint gains;
- the identifier effect, and the null effects of schema and template;
- the collapse of native with opaque IDs;
- the existence of the position bias and its removal by voting;
- H_acc's superiority over the 7B on joint accuracy;
- the 7B's advantage over every 1.5B method on NO_CALL;
- the advantage over BM25 on cross-domain items (paired):
  - 7B +30.5 pp [+23.0, +38.5];
  - 1.5B selected +25.0 [+18.0, +32.0];
  - 1.5B native greedy +16.0 [+8.5, +23.5].

  The 7B vs selected-1.5B cross-domain gap (+5.5 [−1.0, +12.5]) is not significant.

**Not supported, or only provisional:**
- H_no7b's non-inferiority (CI lower bound −2.1 vs a −2-pp margin);
- the single-prompt position fix's non-inferiority;
- every NO_CALL number that rests on checked gold removal (no human audit);
- the advantage of the ungated BM25 top-3 → 7B pipeline. It is highlighted after confirm; dev agrees, but no gate targeted it.

**8. What limitations remain?** See [PAPER1_LIMITATIONS.md](PAPER1_LIMITATIONS.md). Most important:
- no human label audit;
- the lexical shortcut persists in the main tracks;
- a single model family;
- a small synthetic cross-domain set;
- composed (not end-to-end) latency and illustrative costs.

**9. Is Paper 1 ready for manuscript preparation?** **CONDITIONAL GO** (§5).

**10. What additional experiments, if any, are essential?**
1. **Human audit** of the 150-item packet, then a re-score of the frozen confirm outputs. This is the condition for the NO_CALL claims.
2. **Replication of E2 / E3 and the calibration result on one more open model family,** at a small and a larger size (frozen, inference only). This is the condition for claiming the identifier and position mechanisms are general.
3. **A lexically adversarial set with human-verified distractors,** to replace the failed automatic `lex_trap`.
4. **A NO_CALL-safe gate,** pre-registered on fresh data. For example: the BM25 direct path disabled when a calibrated P(call) is low, and a 7B check on confident-1.5B calls. This is the natural fix for G3(d), but it must be tested on data not used here.

Optional:
- end-to-end latency with native generation stopped after the name;
- a dedicated (non-shared) 7B throughput measurement.

## 4. Error distribution (confirm core composite, mutually exclusive outcomes)

| Router | Correct NO_CALL | Correct tool | Unnecessary call | Missed call | Wrong tool | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 242 | 940 | 159 | 116 | 34 | 0 |
| 1.5B routing greedy | 143 | 876 | 248 | 22 | 172 | 30 |
| 1.5B native greedy | 136 | 1,009 | 189 | 36 | 38 | 83 |
| 1.5B calibrated (E1) | 269 | 974 | 132 | 70 | 46 | 0 |
| 7B | 353 | 927 | 48 | 99 | 55 | 9 |
| BM25 top-3 → 7B | 351 | 968 | 50 | 103 | 18 | 1 |
| H_acc | 304 | 1,032 | 93 | 34 | 21 | 7 |

Counts: `confirm.E1.methods.*.core.outcomes` and `confirm.E4.core`.

**How the routers differ:**
- **The 7B and BM25 err toward missed calls** (99 / 116). The 1.5B (even calibrated) and the hybrid err toward unnecessary calls.
- **Invalid outputs:** the native 1.5B produces 83 invalid outputs (hallucinated tool names).
- **Wrong-tool errors** are the routing prompt's main weakness (172). Every name-based, native, retrieval-first or hybrid router brings them to 18–55.

## 5. Decision for manuscript preparation: **CONDITIONAL GO**

**For GO:**
- **The evaluation is independent:** fresh, frozen and sealed, with a regression check against the historical benchmark.
- **The mechanistic findings are clear and statistically supported:** the identifier explains the native-format gain, the position bias is interface-specific, NO_CALL is a calibration problem, and retrieval-first is needed at scale.
- **The negative results are informative:** two pre-registered gates fail narrowly, and the hybrid trades NO_CALL for tool accuracy.
- **Each research question has a defensible answer.**

**Conditions before submission** (essential experiments 1 and 2 above):
- **Human labels:** the label-dependent NO_CALL claims need human labels.
- **A second model family:** the mechanism claims need it.
- **Until then:** those claims must be written as provisional and single-model.

**Not authorized by this decision:**
- **Unchanged scope:** Paper 2 (post-training), Paper 3, SFT, GRPO and online learning remain unstarted and need explicit approval.

## 6. Label-quality screen (automatic, not ground truth)

Items where BM25 (dev threshold), the 7B and the 1.5B native router agree with one another *against* the label (confirm):

| Track | Flagged | Items |
|---|---:|---:|
| family | 20 | 231 |
| nc_irrelevant | 4 | 200 |
| std | 1 | 600 |
| nc_removed, similar, lex_low | 0 | 460 |
| nc_near_miss (provisional) | 8 | 117 |
| cross-domain | 7 | 200 |

- **Overall:** 25 of 1,491 core items (1.7%) are flagged. They are concentrated in the family track: BFCL / When2Call labels whose candidate sets may contain a satisfying tool.
- **These are review candidates for the human audit,** not errors.
