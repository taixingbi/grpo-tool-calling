# Paper 1 — Final evidence summary (after PT-F, D-081)

**Scope:** single-decision tool routing (request + candidates → NO_CALL or one tool).

**Training:** none was run in this round. All results use existing frozen checkpoints and datasets. No human annotation exists.

## Main question

**Can the specialised 1.5B router match or outperform Kimi K3.1 on identical routing tasks at substantially lower latency and cost?**

- **Latency and cost: yes (measured).** On the same 200 items, SFT 1.5B is 5.6× faster at P50 and about 11× faster at P95 than Kimi K3.1, and it is about 500–1,100× cheaper per decision under documented GPU-hour assumptions (Kimi cost estimated at Kimi K3 prices).
- **Accuracy on identical items: not yet established.**
  - **Paper 1 confirm split:** the paired run is blocked by credentials and budget. Protocol and code are ready; the estimated cost is $6.13.
  - **Baseline scale items:** Kimi is clearly more accurate at large candidate sets (82.7% vs 71.9% at K = 100), under a different prompt interface.
  - **Indirect evidence for the Paper 1 split:** SFT beats the frozen 7B there by +2.8 pp [+1.7, +3.9], and the 7B is 10.4 pp below Kimi on the Baseline core. This does **not** establish an SFT vs Kimi ordering.

## Evidence table (identical items within each block)

**Paper 1 confirm** (1,388 primary items; retrospective):

| Method | Joint accuracy | Hard | NO_CALL | Δ vs frozen 7B [95% CI] |
|---|---:|---:|---:|---|
| Base 1.5B | 90.2 | 56.3 | 82.9 | −4.3 [−6.0, −2.7] |
| **SFT 1.5B** (3 seeds) | **97.3 ± 0.5** | **76.8** | **96.4** | **+2.8 [+1.7, +3.9]** (every seed > 0) |
| GRPO 1.5B (3 seeds) | 94.4 ± 0.6 | 63.6 | 91.0 | 0.0 [−1.3, +1.2] |
| SFT → GRPO | 97.3 | 78.3 | 96.6 | +2.8 [+1.6, +4.0] |
| Frozen 7B | 94.5 | 70.3 | 95.5 | — |
| Kimi K3.1 | **not measured** | | | |

**Baseline scale benchmark** (300 requests × 5 K; no request overlap with training):

| Method | K = 5 | K = 100 | Drop | Position gap at K = 100 |
|---|---:|---:|---:|---:|
| SFT (3 seeds) | 86.6 | 71.9 | −14.7 | −1.4 |
| Frozen 7B | 85.3 | 68.0 | −17.3 | — |
| Base | 76.7 | 50.7 | −26.0 | +51.4 |
| GRPO | 81.1 | 57.4 | −23.7 | +42.4 |
| *Kimi (Tool-ID prompt)* | *89.3* | *82.7* | *−6.7* | — |

**Earlier evidence** (D-079 / D-080):
- SFT > GRPO at matched compute (+3.1 pp).
- SFT → GRPO is equivalent to SFT within ±1 pp.
- Kimi on the Baseline core: 93.8% (NO_CALL 85.2%, no better than the 7B).

## Answers to the manuscript questions

1. **Have frontier models solved tool routing?** **No** (D-080). Kimi K3.1 reaches 93.8% on the Baseline core, but 85% on NO_CALL and 83% at K = 100, at 620 ms P50 and about $4.5 per 1,000 decisions.
2. **Is specialised small-model routing still necessary?**
   - **For accuracy:** open until the paired run.
   - **For latency and cost:** the case is strong.
3. **Can SFT match or outperform a frontier model?** **Not established.** It outperforms the frozen 7B on every Paper 1 track measured, and on scale overall. At K ≥ 50 it is well behind Kimi's (unpaired) numbers.
4. **Does GRPO add measurable value beyond SFT?** **No** (negative result kept): +0.0 pp vs the 7B from base, and SFT → GRPO is equivalent to SFT.
5. **Scalability:** the small router degrades with registry size (−14.7 pp from K = 5 to 100). SFT removes the base model's position collapse. Large registries likely need retrieval.
6. **Trade-offs:** {Base, SFT} is the measured Pareto set; Kimi's position depends on the missing accuracy measurement.
7. **Generalisation and failure modes:**
   - **Generalisation:** SFT is independent of tool names (−0.9 pp under name masking) and robust to order.
   - **Remaining weakness:** it still loses 5 pp when lexical overlap is removed.
   - **Residual errors:** concentrate on hard distractors and unseen-family over-calls.
   - **Labels:** 12 NO_CALL labels look possibly ambiguous (provisional).

## Recommendation: **CONDITIONAL GO** for the Paper 1 manuscript

**Framing:** efficient specialised routing.
- SFT is the method; GRPO is a documented negative result.
- The frontier model is the accuracy reference at large K.

**Blocking condition before submission:** the **paired Kimi K3.1 run on the Paper 1 confirm split.** It needs a least-privilege Bedrock identity and a budget (≈ $6; ≈ $16 with the name-interface scale run).

**Other open items:**
- **Second model family:** deferred.
- **Human audit:** deferred until the manuscript is substantially complete; materials are prepared.
- **Retrieval-to-shortlist evaluation** for K ≥ 50: a possible addition.
