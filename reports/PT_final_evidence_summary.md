# Paper 1 — Final evidence summary (D-082)

**Scope:** single-decision tool routing (request + candidate tools → NO_CALL or one tool).

**This round:**
- **No training.** All results use existing frozen checkpoints and datasets.
- **No human annotation.** Hard and some NO_CALL labels are rule-derived (provisional).
- **Comparisons:** retrospective (every split was analysed before). Kimi K3.1 is a single non-deterministic run.

## Main question

**Can the specialised 1.5B router match or outperform Kimi K3.1 on identical routing tasks at substantially lower latency and cost?**

**On the pre-registered headline items it matches Kimi, at about 5× lower latency and about 480× lower cost. It does not match Kimi on hard semantic distractors or on very large candidate sets.**

**Identical items, prompt and scoring** (Paper 1 confirm; SFT = 3 seeds):

| Subset | SFT 1.5B | Kimi K3.1 | SFT − Kimi [95% CI] | Verdict |
|---|---:|---:|---|---|
| **Primary composite** (1,388: seen, unseen tools, NO_CALL, unseen families) | **97.3 ± 0.5** | 97.1 | **+0.2 [−0.7, +1.1]** | **non-inferior within 1 pp** (not superior) |
| NO_CALL track (400) | 98.3 | 95.0 | +3.3 [+1.3, +5.4] | SFT better |
| **Hard semantic distractors** (300, provisional labels) | 76.8 | **90.7** | **−13.9 [−18.6, −9.6]** | **Kimi better** |
| All 1,688 | 93.6 | **96.0** | −2.3 [−3.5, −1.2] | Kimi better (driven by hard) |

**Efficiency:**

| Measure | SFT 1.5B | Kimi K3.1 |
|---|---|---|
| Latency P50 / P95 | 118 / 228 ms (single stream, RTX 3090) | 586 / 1,040 ms (2,921 incl. retries) |
| Cost per 1,000 decisions | $0.0066 (at an assumed $0.50 / GPU-h, 30% utilisation; $0.001–0.08 over the sensitivity range) | $3.14 (measured tokens × Kimi K3 prices; estimate, not an invoice) |

**Candidate scale** (Baseline scale benchmark, 300 requests × K = 5–100; **matched prompts**, D-083):

| Router | K = 5 | K = 100 |
|---|---:|---:|
| SFT | 86.6 | 71.9 |
| Kimi | 89.7 | 82.3 |

- **SFT − Kimi:** −3.1 [−6.3, +0.2] at K = 5, −10.4 [−15.4, −5.7] at K = 100, pooled −6.6 [−9.7, −3.6]. **Not equivalent** (±2 pp margin).
- **Kimi's advantage** is tool selection; SFT keeps better NO_CALL accuracy at every K.
- **SFT vs the 7B:** +3.0 pp [+0.6, +5.5].

## Answers to the manuscript questions

1. **Have frontier models solved tool routing?**
   - **No.** On the Baseline, Kimi reaches 93.8% core but 85% on NO_CALL and 83% at K = 100 (D-080).
   - **On the Paper 1 split** it reaches 97.1%, yet over-calls on 7.4% of NO_CALL items.
2. **Is specialised small-model routing still necessary?**
   - **Not for raw accuracy on ordinary routing:** a frontier model is as accurate there.
   - **It is the efficient option:** the same headline accuracy at about 480× lower cost and 5× lower latency, with better NO_CALL behaviour.
   - **Where it is not enough:** for hard distractors and very large registries the frontier model remains clearly better.
3. **Can SFT match or outperform a frontier model?**
   - **It matches** on the primary composite (non-inferior within 1 pp).
   - **It outperforms only on NO_CALL** decisions.
   - **It underperforms** on hard distractors (−13.9 pp).
4. **Does GRPO add measurable value beyond SFT?** **No** (negative result):
   - GRPO from base is below SFT (−2.9 pp) and below Kimi (−2.7 pp);
   - SFT → GRPO equals SFT.
5. **Scalability:** the small routers degrade with registry size (SFT −14.7 pp from K = 5 to 100; Kimi −7.3 pp, matched). The gap to Kimi grows from about 3 to about 10 pp. SFT removes the base model's position collapse. Retrieval to a shortlist is the likely remedy (untested here).
6. **Trade-offs:** see the Pareto sets below.
7. **Generalisation and failure modes:**
   - **Robust to:** name masking (−0.9 pp) and candidate order.
   - **Sensitive to lexical overlap:** −5 pp when it is removed.
   - **SFT's errors:** hard tool selection.
   - **Kimi's errors:** over-calling.
   - **Labels:** 12 possibly ambiguous NO_CALL labels (provisional).

**Pareto sets:**
- **Primary items:** {Base, SFT}.
- **All items including hard:** {Base, SFT, SFT → GRPO, Kimi}.

## Recommendation: **GO** for Paper 1 manuscript preparation (with stated limitations)

**Framing:** a specialised SFT router reaches frontier-level accuracy on standard routing at a fraction of the cost and latency. GRPO adds nothing. Hard semantic distractors and large registries remain open problems where frontier models lead.

**Limitations to state:**
- no human annotation;
- one model family;
- one GRPO recipe;
- one non-deterministic Kimi run;
- Kimi cost estimated at K3 prices;
- retrospective split reuse;
- a lexical shortcut on ordinary tracks;
- hard and NO_CALL labels unverified;
- the Kimi K = 100 position variants not run (budget).

**Optional before submission** (not started):
- a targeted human audit of the hard and flagged NO_CALL items;
- a second model family;
- retrieval-to-shortlist at K ≥ 50.
