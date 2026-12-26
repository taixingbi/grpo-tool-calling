# Paper 1 — N7-C: literature and novelty review (decoupling *when to call* from *which tool*)

**Decision:** D-089.

**Verification:**
- **Checked against:** primary pages (arXiv abstract pages, ACL Anthology, PMLR, NeurIPS / ICLR proceedings listings) on 2026-12-25.
- **Marked †:** IDs confirmed but the publisher page was unreadable. Metadata comes from secondary indexes (dblp / DOI resolvers); check before printing.
- **Marked ‡:** the venue comes from a secondary listing (arXiv shows no venue).
- **Abstract-level only:** claims rest on abstracts unless stated otherwise. Paper bodies were not checked.
- **Carried over:** earlier N1 entries (GRPO, DAPO, Reinforce-Rej, LUFFY, ToolRL, Tool-N1, ToolRet, hard-negative tool selection) are in `PT_N1_literature_review.md`.

## 1. Selective classification and abstention

| Work | What it establishes |
|---|---|
| Chow, *On optimum recognition error and reject tradeoff*, IEEE Trans. Inf. Theory 16(1), 1970, DOI 10.1109/TIT.1970.1054406 † | the optimal reject rule and the error–reject trade-off |
| Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks*, NeurIPS 2017, arXiv:1705.08500 | thresholding a trained network's confidence; risk–coverage curves with guaranteed risk |
| Geifman & El-Yaniv, *SelectiveNet*, ICML 2019, PMLR 97:2151–2159 | prediction and an abstain head trained jointly, vs post-hoc thresholding |
| Wen et al., *Know Your Limits: A Survey of Abstention in LLMs*, TACL 13 (2025), 2025.tacl-1.26, arXiv:2407.18418 | a taxonomy of LLM abstention methods, benchmarks and metrics |
| Zhang et al., *R-Tuning*, NAACL 2024, arXiv:2311.09677 | training LLMs to refuse when knowledge is missing |

**Implication:** a call threshold on a model score, evaluated by risk–coverage, is textbook selective classification. "Method D" (calibration only) is the standard baseline, not a contribution.

## 2. Calibration

| Work | What it establishes |
|---|---|
| Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017, arXiv:1706.04599 | miscalibration in modern networks; temperature scaling |
| Kadavath et al., *Language Models (Mostly) Know What They Know*, arXiv:2207.05221 (preprint) | LLM self-evaluation (P(True), P(IK)); calibration degrades on new tasks |

## 3. Open-set recognition and detecting unknowns

| Work | What it establishes |
|---|---|
| Scheirer et al., *Toward Open Set Recognition*, IEEE TPAMI 35(7), 2013, DOI 10.1109/TPAMI.2012.256 † | open-space risk; rejecting inputs outside the known classes |
| Bendale & Boult, *Towards Open Set Deep Networks* (OpenMax), CVPR 2016, arXiv:1511.06233 | an explicit "unknown" probability in deep classifiers |
| Hendrycks & Gimpel, *A Baseline for Detecting Misclassified and Out-of-Distribution Examples*, ICLR 2017, arXiv:1610.02136 | maximum-softmax scores for error and out-of-distribution detection |

**Implication:** NO_CALL is the open-set "none of the K candidates" class. Detecting it as a separate score from choosing among the knowns is established.

## 4. Hierarchical and decoupled classification

| Work | What it establishes |
|---|---|
| Silla & Freitas, *A survey of hierarchical classification across different application domains*, Data Min. Knowl. Discov. 22, 2011, DOI 10.1007/s10618-010-0175-9 † | local (per-node) vs global hierarchical classifiers; "call / no-call → which tool" is a two-level hierarchy (page range inconsistent across sources) |
| Kang et al., *Decoupling Representation and Classifier for Long-Tailed Recognition*, ICLR 2020, arXiv:1910.09217 | decoupled training stages beat joint training under imbalance; precedent for "separate signals, shared backbone" |

## 5. Tool relevance detection: when to call

| Work | What it establishes | Overlap with N-series |
|---|---|---|
| **Huang et al., *MetaTool Benchmark: Deciding Whether to Use Tools and Which to Use*, ICLR 2024 ‡, arXiv:2310.03128** | **explicitly separates tool-usage awareness (yes / no) from tool selection**, including similar-tool distractors and a "none of these" reliability subtask; evaluation only | **the two-decision decomposition is not new** |
| **Ross et al., *When2Call: When (not) to Call Tools*, NAACL 2025, 2025.naacl-long.174, arXiv:2504.18851** | isolates the call / ask / refuse decision; finds community models over-call; adding "don't call" SFT data makes models over-conservative (BFCL AST −6.2% at 4B), partly fixed by RPO preference training | **directly anticipates our D-086 abstention shift** |
| Patil et al., *BFCL*, ICML 2025, PMLR 267:48371–48392; Gorilla, arXiv:2305.15334 | function-call evaluation including abstention (the irrelevance category is on the leaderboard; not checked in the paper text) | — |
| Lin et al., *Hammer*, arXiv:2410.04587 | function masking plus a dedicated irrelevance-detection dataset | — |
| Chen et al., *Enhancing Function-Calling Capabilities in LLMs…*, arXiv:2412.01130 | a "Decision Token" with synthetic non-call data improves relevance detection: an explicit decision step inside one model (abstract) | closest to a trained decision step |
| **Sun et al., *LLM Agents Already Know When to Call Tools – Even Without Reasoning*, NeurIPS 2026, arXiv:2605.09252** | a linear probe reads tool necessity from hidden states (AUROC 0.89–0.96); Probe&Prefill steers calls | Decision 1 is readable as a separate signal |
| Cheng et al., *Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap*, NeurIPS 2026, arXiv:2605.14038 | separates knowing a tool is needed (cognition) from calling (execution); 26.5–54% mismatch | — |
| Qian et al., *SMART*, Findings ACL 2025, arXiv:2502.11435; Li et al., *MeCo*, ACL 2025, arXiv:2502.12961; Wang et al., *Acting Less is Reasoning More* (OTC-PO), arXiv:2504.14870; Wu et al., *To Call or Not to Call*, arXiv:2605.00737 | the tool-overuse / necessity line: training, probes or costs to reduce unnecessary calls; mostly tool vs parametric knowledge, not K-way selection | — |

## 6. Tool selection, routing and retrieval: which tool

| Work | What it establishes |
|---|---|
| Qin et al., *ToolLLM*, ICLR 2024 ‡, arXiv:2307.16789 | API retriever + selection over 16k APIs (retrieve-then-select pipeline) |
| Shi et al., *ToolRet*, ACL 2025, arXiv:2503.01763 | tool retrieval is hard for IR models; weak retrieval hurts downstream |
| Liu et al., *ToolACE*, ICLR 2025 ‡, arXiv:2409.00920 | synthetic function-calling data (irrelevance data not confirmed from the abstract) |

## 7. Post-training: multi-objective, hard negatives, RL for tool use

| Work | What it establishes |
|---|---|
| Ramé et al., *Rewarded soups*, NeurIPS 2023, arXiv:2306.04488 | a Pareto front by interpolating per-reward fine-tunes |
| Zhou et al., *MODPO*, Findings ACL 2024, arXiv:2310.03708 | multi-objective preference optimisation |
| Xiong et al., *ANCE*, ICLR 2021, arXiv:2007.00808; Robinson et al., *Contrastive Learning with Hard Negative Samples*, ICLR 2021, arXiv:2010.04592 | hard-negative training for discrimination |
| Qian et al., *ToolRL*, arXiv:2504.13958; Zhang et al., *Nemotron-Research-Tool-N1*, arXiv:2505.00024 | GRPO / rule-based RL for tool calling |
| **Liang, *Tools Inside-Out: Improving Post-Training of LLMs for Function Calling*, arXiv:2612.35696 (21 Dec 2026, preprint)** | **SFT gives most of the gain, with limited further gains from DPO / GRPO; "Hard-Negative Refusals" (look-alike tools → no call)** |

**Overlap:** the most recent and closest work to N2–N4. It is concurrent and must be cited.

## 8. Is "separate when-to-call and which-tool" established?

**Already established:**
- **As evaluation:** separating the two decisions is standard (MetaTool, When2Call).
- **As a framing:** call / no-call as selective classification or open-set rejection is textbook (Chow; Geifman & El-Yaniv; Scheirer; Bendale & Boult).
- **As a readable signal:** the call decision can be read and steered from hidden states (Sun et al.; Cheng et al.).
- **Our D-086 finding:** hard "don't call" data makes models over-conservative and trades off tool accuracy (When2Call; Tools Inside-Out).
- **Our D-088 finding:** RL adds little over SFT for function calling (Tools Inside-Out; also our D-079).

**Not found (search not exhaustive):**
- **A trained decoupled router:** a study that *trains* separate call-decision and tool-discrimination objectives for single-turn routing over K = 5–100 candidates, and compares them with calibration-only baselines **at matched call rates** with paired transition analysis.
- **The reverse attribution:** a study showing that RL gains in tool routing are fully reproduced by a call threshold, while hard-negative SFT gains are not.

**Genuinely open questions (narrow):**
1. **Selection at large K:** does any post-training improve Decision 2 at large K beyond plain SFT? N7-A: no method beat S-conv on discrimination, and the frontier gap is mostly Decision 2.
2. **Calibration vs decoupled training:** at matched call rate, does a decoupled training signal beat (a) a calibrated single model and (b) a composite of existing models? N7-B, then N7-D.
3. **Detection vs scale:** why does call detection degrade with K (AUROC 0.95 → 0.77)? Is it candidate-list length, the sum over first tokens, or semantic crowding?

**Novelty verdict:**
- **Not novel:** the decomposition, the abstention trade-off and "RL ≈ calibration" are not novel as ideas. Combining selective classification with tool routing is not novel either.
- **A possible contribution, as a careful empirical study:** matched-call-rate evaluation of post-training methods for routing over large candidate sets, with exact downward calibration controls and selection-bias-free forced-choice discrimination.
- **That is an evaluation contribution, not an algorithm.** A method contribution would need R3 (PT_N7B §6) to pass and then confirmation on a fresh set.
