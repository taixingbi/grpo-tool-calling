> **ARCHIVED milestone (2026-12-25, D-084).** It is not a submission draft: the methodological contribution was judged insufficient. The empirical results it reports remain valid and are preserved unchanged. Further work: phases N1–N5 (`reports/PT_N*`).

# Small Specialised Tool Routers: SFT Matches a Frontier LLM on Standard Routing at a Fraction of the Cost, and GRPO Does Not Help

*Draft v0.1 (2026-12-25).*

**Source of every number:** the repository reports named in brackets. A placeholder `[cite: …]` marks a reference still to be added; no citation has been invented.

**Status:** **no human annotation exists.** The hard-track and gold-removed NO_CALL labels are rule-derived and marked provisional throughout.

---

## Abstract

Agent systems decide before every step whether to call a tool, and which one. We study this **single-decision tool routing** problem: given a request and a list of candidate tools (names and descriptions), output NO_CALL or exactly one tool.

**Methods compared:**
- supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) of a 1.5B instruction model (Qwen2.5-1.5B-Instruct, LoRA);
- a frozen 7B model;
- a frontier general-purpose LLM (Kimi K3.1 on Amazon Bedrock).

**Benchmarks:** independent benchmarks with seen and unseen tools, unseen request families, NO_CALL cases, lexically hard distractors, and candidate sets of 5–100 tools.

**Findings:**
1. **SFT is the effective method.** Over three training seeds on a fresh sealed confirmation split, SFT reaches 97.3 ± 0.5% joint accuracy vs 90.2% for the frozen base. It beats GRPO (94.4 ± 0.6%) in every seed and at matched GPU time.
2. **GRPO adds nothing after SFT.** SFT → GRPO is equivalent to SFT within ±1 pp. We trace this to reward-signal saturation and to prompts GRPO never solves.
3. **Paired with the frontier model** on identical items, the SFT router is **non-inferior to Kimi K3.1 on standard routing**: 97.3 vs 97.1%, Δ +0.2 pp [−0.7, +1.1]. It is **better on NO_CALL decisions**, and about **5× faster and ~480× cheaper per decision**.
4. **It remains clearly worse on hard semantic distractors** (76.8 vs 90.7%) **and on large registries.** With 100 candidate tools it reaches 71.9% vs Kimi's 82.3% (−10.4 pp [−15.4, −5.7], identical prompts, clustered by request); the gap is about 3 pp at 5 tools.

Specialised small routers are therefore an efficient replacement for frontier models on routine routing, but not yet on the hardest routing decisions.

## 1. Introduction

**The decision:** tool-using agents repeatedly decide whether a tool is needed and which one fits [cite: tool-use agents; ReAct-style frameworks]. The decision is frequent, latency-sensitive and paid per call when a hosted frontier model makes it.

**Two questions:**
1. Have frontier LLMs already solved this decision?
2. Can a small, specialised model make it as well, at a fraction of the cost?

**Contributions:**
1. **A leakage-controlled routing benchmark suite** (Baseline P1-B, and the Paper 1 partition with a fresh sealed confirmation split), with audits for template, near-duplicate, tool-name and family overlap, and explicit reporting of lexical shortcuts.
2. **A controlled comparison of SFT and GRPO** for routing:
   - three seeds;
   - compute- and exposure-matched arms;
   - a reward-signal analysis explaining why GRPO after SFT is ineffective.
3. **A paired frontier comparison** on identical items, prompts and scoring, with latency and cost accounting, plus scalability to 100 candidate tools and controlled perturbations (name masking, order, lexical-overlap removal).

## 2. Related work

- **Tool-use benchmarks and datasets:** [cite: BFCL; When2Call; xLAM / APIGen; Glaive function calling; ToolBench / ToolLLM; API-Bank].
- **Tool retrieval and selection over large registries:** [cite: tool retrieval; Gorilla].
- **RL for LLMs with verifiable rewards:** [cite: PPO; GRPO / DeepSeekMath; RLVR].
- **Small specialised models vs frontier models:** [cite: distillation; small-model routing / cascades].

*[to write]*

## 3. Task and benchmarks

**Task:**
- **Input:** a user request and K candidate tools (identifier, name, description).
- **Output:** `NO_CALL` or exactly one candidate.
- **Scoring:** a strict parser counts anything else as invalid. **Joint accuracy** counts a correct NO_CALL or a correct tool.

**Baseline benchmark (P1-B confirm; 5,600 items):**
- **Core (4,100):** seen tools, unseen tools, unseen request families (BFCL, When2Call, environment) and hard distractors.
- **Scale (1,500):** the **same 300 requests** at K = 5, 10, 20, 50, 100.

**Paper 1 partition** (an independent rebuild; tool groups by name hash):
- **Training:** training tools only.
- **Dev:** 837 items.
- **Opened test split:** 2,400 items.
- **Fresh sealed confirmation split (1,688):** seen 400, unseen tools 500, NO_CALL 400, unseen families 88, plus 300 hard distractors with provisional labels.
- **Independence:** 0 exact / template / near-duplicate overlap with training.
- **Primary composite:** 1,388 items (all tracks except hard) [PT_dataset_audit, PT_R1].

**Disclosed weaknesses:**
- **Lexical shortcut:** a per-item BM25 router picks the gold on 94–98% of ordinary tool items (22% on hard).
- **Functional aliases:** 31% of unseen-tool items have a functional alias among the training tools.
- **No human labels.**

## 4. Methods

**Model:** Qwen2.5-1.5B-Instruct with LoRA (r 16, α 32, all projections).

**Interface:** tool **names** as identifiers, chosen on dev from the frozen model; opaque Tool IDs cost −13 pp [PT_sft_results].

**Training arms:**

| Arm | Recipe |
|---|---|
| SFT | 1 epoch over 8,000 labelled items, lr 1e-4, effective batch 16, dev-selected checkpoint |
| GRPO | binary decision reward (1 = correct decision), G = 8 rollouts, 8 prompts per step, lr 1e-5, KL β 0.04, 150 steps (300 for an extension) |
| SFT → GRPO | GRPO from the merged SFT model |
| Filtered GRPO | GRPO on prompts with mixed SFT outcomes |

**References:**
- the frozen base;
- frozen Qwen2.5-7B-Instruct;
- **Kimi K3.1** (Bedrock Converse, the same prompt and parser, default decoding: temperature is not settable, so it is non-deterministic);
- BM25 and BGE-M3 (Baseline).

**Statistics:**
- **Bootstrap:** paired item bootstrap; cluster bootstrap by request for scale.
- **Tests:** sign-flip permutation tests; Holm correction for the pre-registered family.
- **Multi-seed arms:** per-item seed averaging, with seed spread reported separately.
- **Equivalence:** claimed only by TOST against a pre-registered margin.

## 5. Results

### 5.1 Frontier models have not solved routing [BASELINE_frontier_model]

| Measure | Kimi K3.1 (Baseline benchmark) | Frozen 7B |
|---|---:|---:|
| Core | 93.8% | 83.4% |
| NO_CALL | 85.2% (Δ +0.4 pp, n.s.) | 84.8% |
| K = 100 | 82.7% | — |

- **Efficiency:** 620 ms P50 and about $4.5 per 1,000 decisions.
- **Pre-registered outcome:** "significant problems remain".

### 5.2 SFT beats GRPO and the base, consistently across seeds [PT_R2]

**Fresh sealed confirmation** (Holm over Q1–Q5):

| Comparison | Δ (pp) | 95% CI |
|---|---:|---|
| SFT − base | +7.1 | [+5.7, +8.6] |
| GRPO − base | +4.2 | [+3.2, +5.4] |
| SFT − GRPO | +2.9 | [+2.0, +3.8] |

- **Consistency:** every seed's paired CI excludes 0.
- **Seed spread:** SD ≈ 0.5 pp.

### 5.3 The SFT advantage survives compute matching [PT_R3]

| Comparison | GPU time (SFT : GRPO) | Δ (pp) | 95% CI |
|---|---|---:|---|
| Matched GPU time | 0.35 : 0.41 h (GRPO given 17% more) | **+3.1** | [+2.2, +4.1] |
| Identical 1,200 prompts | 0.064 : 0.606 h (SFT uses 9.5× less) | +0.7 | [−0.3, +1.7], inconclusive |

**Speed:** SFT after 5 GPU-minutes beats GRPO after 73.

### 5.4 Why GRPO after SFT does not help [PT_R6]

- **Signal saturation from any start:** GRPO from base saturates its own pool too; informative (mixed-reward) groups fall from 39.5% to 7.6% by step 300.
- **Prompts GRPO cannot learn:** prompts it never solves (5.7–7.1%) give zero advantage, so GRPO cannot learn them. SFT's labels reduce them to 1.7%.
- **More signal does not help:** restoring signal by difficulty filtering (3.6 informative groups per step) moved the policy but did not improve test accuracy. The remaining errors lie in item types absent from training (hard distractors, other request families).
- **Equivalence:** SFT → GRPO is equivalent to SFT within ±1 pp (TOST).

### 5.5 Scalability to 100 tools [PT_F2]

**Benchmark:** the same 300 requests at K = 5–100. There is no request-level overlap with training; about half the gold tools were seen in training, and results hold for unseen gold tools too.

**Joint accuracy, K = 5 → K = 100** (identical name-based prompts for all routers):

| Router | K = 5 | K = 100 | Drop |
|---|---:|---:|---:|
| Kimi K3.1 | 89.7 | 82.3 | −7.3 pp |
| SFT | 86.6 | 71.9 | −14.7 pp |
| Frozen 7B | 85.3 | 68.0 | −17.3 pp |
| GRPO | 81.1 | 57.4 | −23.7 pp |
| Base | 76.7 | 50.7 | −26.0 pp |

**Paired SFT − Kimi:**

| K | Δ (pp) | 95% CI |
|---|---:|---|
| 5 | −3.1 | [−6.3, +0.2] |
| 20 | −6.7 | — |
| 100 | −10.4 | [−15.4, −5.7] |
| Pooled (clustered by request) | −6.6 | [−9.7, −3.6] |

**Equivalence:** not within the pre-registered ±2 pp margin.

**Where the gap comes from:** tool selection among many candidates (wrong-tool rate at K = 100: SFT 27.8% vs Kimi 14.3%). SFT keeps the better NO_CALL accuracy at every K (83.7 vs 75.6% at K = 100).

**Position:** SFT eliminates the base model's last-position collapse at K = 100 (+51 pp gap → −1 pp).

**Cost of scale:** Kimi's cost grows from $3.07 to $12.19 per 1,000 decisions as the candidate list grows; SFT's local latency grows from 89 to 198 ms.

### 5.6 Robustness [PT_F3, PT_R7]

| Perturbation | SFT | Base | Frozen 7B |
|---|---:|---:|---:|
| Tool names masked | −0.9 pp | −15.5 pp | −1.0 pp |
| Candidate order permuted | no effect | — | — |
| Request–description word overlap removed | −5.0 pp | — | −9.9 pp |

**Position bias:** SFT removes the base model's position bias (gold-first vs gold-last gap: 21–23 pp → ≈ 0).

### 5.7 Paired frontier comparison [PT_F1]

**Identical 1,688 items, prompt and scorer:**

| Subset | SFT 1.5B | Kimi K3.1 | SFT − Kimi [95% CI] | Verdict |
|---|---:|---:|---|---|
| Primary composite | 97.3 ± 0.5 | 97.1 | **+0.2 [−0.7, +1.1]** | non-inferior within 1 pp |
| NO_CALL track | 98.3 | 95.0 | +3.3 [+1.3, +5.4] | SFT better |
| Hard distractors | 76.8 | **90.7** | **−13.9 [−18.6, −9.6]** | Kimi better |

**Error profiles:**
- **Kimi:** over-calls (false-call rate 7.4%).
- **SFT:** misses or mis-selects slightly more often (2.0% vs 0.7%).

### 5.8 Accuracy, latency and cost [PT_F4]

| Measure | SFT 1.5B | Kimi K3.1 |
|---|---|---|
| P50 latency | 118 ms (one RTX 3090) | 586 ms |
| P95 latency | 228 ms | 1,040 ms |
| Cost per 1,000 decisions | $0.0066 (assumption: $0.50 / GPU-h, 30% utilisation; range $0.001–0.08) | $3.14 (estimated at Kimi K3 prices; $3.07–12.19 at K = 5–100) |

**Pareto set:** {Base, SFT} on the primary composite; Kimi joins when hard items are included.

## 6. Discussion

*[to write]*
- **When SFT is enough:** labels reach exactly the decisions a binary-reward GRPO never samples correctly.
- **The frontier advantage concentrates** in hard semantic distractors and large registries. These are candidates for retrieval-to-shortlist or targeted data, not for more RL with the same reward.
- **Practical recipe:** a specialised SFT router for routine routing, with a frontier fallback for hard / large-K cases (a cascade is not evaluated here).

## 7. Limitations

- **Labels:** no human annotation; hard and some NO_CALL labels are provisional. 12 NO_CALL labels are flagged as possibly ambiguous.
- **Models:** one trained model family; one GRPO recipe; one frontier model (Anthropic models were inaccessible to the account), run once, non-deterministically; its cost is estimated at K3 prices.
- **Retrospective reuse:** the paired frontier comparisons reuse already-analysed splits.
- **Benchmark properties:** a lexical shortcut on ordinary tracks; functional equivalence among tools is not measured; registries of at most 100 tools from public datasets.
- **Latency:** setups differ (local single stream vs Bedrock); local cost rests on stated GPU-hour assumptions.

## 8. Reproducibility

**Frozen artifacts:** manifests and freezes in `data/manifests/derived/` and `results/PT_*freeze*.json`, plus the code paths in `REPOSITORY_INDEX.md`.

**Frontier runs:** bedrock-runtime `benchmarks/tool_routing` (sanitized summaries and manifests per run).
