# Paper 1 — N9-A: literature and novelty review for semantic tool discrimination

**Decision:** D-092.
**Status:** CPU-only review.
- Every work in the table below was opened and checked: arXiv abstract page, ACL Anthology or OpenReview. RankNet, ListNet and ListMLE are the exception: they were confirmed through ICML, DBLP and Microsoft Research search results.
- Method sections were read for SLiC, BRIO, RRHF, PRO, CPO, Click, FIRST, LLM-as-Jev, ToolMATH and 2610.35981.
- Works already verified in [PT_N8_research_gap_review.md](PT_N8_research_gap_review.md) are not re-checked here (MetaTool, When2Call, ToolLLM, ToolACE, BFCL, LongFuncEval, RAG-MCP, ToolScope, MagicSelector, COLT, RankGPT, RankZephyr, LiPO, Tools Inside-Out).

## Verdict

- **No defensible methodological gap exists for the proposed losses.** Both are already published objectives, applied here to the tool names listed in the prompt:
  - **E2** (SFT + pairwise or InfoNCE on teacher-forced name likelihoods) is Click (hinge form) or CPO (logistic form). FIRST already trains an in-context generative ranker with LM + pairwise rank loss.
  - **E3** (SFT + listwise softmax over the K candidates) is the first factor of PRO, i.e. ListNet top-1 on sequence log-likelihood, plus SFT. LLM-as-Jev already applies a listwise gold-option loss to options listed in the prompt, with a small LoRA-tuned Qwen.
- **The dataset is a design refinement, not a new paradigm.** It refines ToolMATH (distractor-similarity levels × k) by matching request, gold, K and context length.
- **Recommended framing: an empirical contribution.** The question is whether a known candidate-normalised likelihood loss improves a small generative selector's forced-choice discrimination among functionally distinct near-duplicates beyond tightly matched SFT, under a length-matched density design, at large K.
- **Prior expectation is pessimistic:**
  - 2610.35981 and 2510.14824 report that such objectives lose to matched SFT.
  - Our own N3 / N7-B results (hard-negative SFT and GRPO do not change forced-choice discrimination) point the same way.
- **A well-powered, well-controlled null is a legitimate registered outcome.**

## Closest work

| Part | Closest prior | Relation |
|---|---|---|
| E2 (hinge) | Click, Findings ACL 2023 (2306.03350) | L = L_LM + α · max(0, γ + log P(y⁻) − log P(y⁺)): identical form |
| E2 (logistic) | CPO, ICML 2024 (2401.08417) | −log σ(β Δ log π) + NLL, no reference model: identical form |
| E2 family | SLiC (2210.00045), BRIO (ACL 2022), RRHF (NeurIPS 2023), SimPO (NeurIPS 2024) | Margin or rank loss on sequence log-likelihood plus a likelihood term |
| E2 / E3 setting | FIRST, EMNLP 2024 (2406.15657) | Generative LLM with candidates in context; L_LM + λ · RankNet on first-token logits of the candidate identifiers |
| E3 (loss) | PRO, AAAI 2024 (2306.17492) | Softmax over the log-likelihoods of the candidates + β · SFT, optional temperature |
| E3 (application) | LLM-as-Jev (2610.02076, Oct 2026; preprint) | Listwise gold-option NLL over in-context options (trie-local renormalisation) + KL anchors; Qwen3-0.6B / 4B with LoRA; intent routing ≤ 151 options; no tool selection |
| Dataset | ToolMATH (2602.21265; submission) | Five distractor-similarity levels × k ∈ {5, 10, 20, 50}; context length not controlled; evaluation only |
| Dataset | TwIntent-Bench (2612.39366), ToolMenuBench (2606.15508), MetaTool "similar choices" | Twin tools, menu size × distractor type, similar-choice subtask; evaluation only |
| Near-duplicate training | DiaFORGE (ACL 2026 Findings, 2507.03336) | SFT on dialogues that require disambiguating near-duplicate tools |
| Retriever side | ToolRet (ACL 2025), PORTS (EMNLP 2025), MassTool, MagicSelector | Contrastive or listwise training of retrievers and rerankers, not of the in-context generative selector |
| Negative priors | 2610.35981 (Oct 2026); 2510.14824 | Unlikelihood / NPO / DPO + NLL on Qwen3-4B with LoRA, including a wrong-tool negative class, never beat a step-matched SFT control (−2.6 to −20.8 pp held-out). SFT beats contrastive training for LLM rerankers. |
| Hard negatives | DPR, ANCE, RocketQA | Mined negatives; the false-negative (denoising) issue |

**Do not rely on the following:**
- **Withdrawn:** 2606.16364 ("Looking Is Not Picking", v3) has been withdrawn.
- **Preprints:** LLM-as-Jev, 2610.35981 and TwIntent-Bench have no peer-reviewed venue yet.
- **Not confirmed:** the full SLiC-HF loss, what AutoTool's ranking loss ranks, and ToolMenuBench's distractor categories.
- **Not opened:** NesTools, ToolHop, ToolSandbox, τ-bench and ToolPlanner.

## Per method

### E2: SFT + InfoNCE over mined functional near-duplicates

- **Existing approaches:** Click, CPO, SLiC, BRIO, RRHF (sequence-likelihood margin or rank losses with an LM term); FIRST (in-context candidates, pairwise loss).
- **Difference:** the negatives are the alternative tools already in the prompt. They are mined by embedding similarity and filtered by a rule-based functional-distinction check (read vs write, current vs historical, and so on). The scored span is a short name (4.3 tokens on average, including the terminator). The call decision is held fixed in evaluation.
- **Potential novelty:** none methodological. At most an empirical domain-transfer question.
- **Open question:** SFT's softmax over the vocabulary already pushes competing names down. Does restricting the normaliser to mined near-duplicates add discrimination beyond SFT on identical prompts?
- **Required controls:**
  - matched-data SFT (E1);
  - name-weighted SFT (E1w);
  - compute-matched SFT if the overhead exceeds 25%;
  - E2 with random negatives (follow-up);
  - dev-only, pre-fixed λ / τ;
  - forced choice and matched call rate;
  - ≥ 3 seeds before any claim;
  - unseen tools and held-out families.

### E3: SFT + listwise softmax over all K candidates

- **Existing approaches:** PRO, ListNet / ListMLE, LLM-as-Jev, FIRST, RankZephyr.
- **Difference:** global normalisation over complete name sequences, rather than first-token logits (FIRST) or trie-local renormalisation (Jev); an SFT anchor; K up to 100 at controlled density.
- **Potential novelty:** none as a loss.
- **Analytic result** (verified numerically in `tests/test_pt_n9.py::test_listwise_tau1_is_weighted_sft_when_candidates_hold_the_mass`):
  - At τ = 1 with summed log-likelihood, L_SFT + λ · L_E3 = (1 + λ) · L_SFT + λ · log Σ_c P(c).
  - For one-token names, the gradient differs from (1 + λ)-weighted SFT by exactly λ (p − q_C), where q_C is p renormalised over the candidate set.
  - In the regime a trained SFT model is in (nearly all mass on candidate names; the forced-choice invalid rate in N7-B was about 0), **E3 at τ = 1 is name-weighted SFT**. The lead review's description of the second term as "automatic hard-negative focus" holds only when much mass lies outside the candidate set.
  - Hence: name-weighted SFT (E1w, w = 1 + λ) is the exact control. E3 is registered only at τ = 0.5, where the identity breaks.
- **Required controls:** as for E2, plus E3 restricted to E2's negatives (the bridge condition; follow-up) and a τ = 1 point (covered by E1w).

### E2 vs E3: one family

- **Shared form:** both are a softmax CE of the gold over a set of packed candidate scores. They differ in two ways:
  1. **The normalisation set:** mined functional near-duplicates (≤ 8) vs all K.
  2. **The temperature:** 1 vs 0.5.
- **Neither reduces to the other in general.** Both converge to a hard-negative margin loss when the model's top confusers are in the mined set and τ → 0.
- **Registered as two variants of one family, not two methods** (see [PT_N9C](PT_N9C_training_methodology.md)). E3 at τ = 1 is consolidated into the E1w control.

### Controlled distractor-density dataset

- **Existing:** ToolMATH (closest), TwIntent-Bench, ToolMenuBench, MetaTool; NoLiMa for separating context length from difficulty.
- **Difference:**
  - matched triples (same request, gold, K) with nested near-duplicate sets;
  - random replacements matched to within 0.4% median prompt tokens;
  - K up to 100;
  - a rule-based functional-distinction taxonomy;
  - used for training and evaluation of a 1.5B generative selector.
- **Open question:** whether the "functionally distinct" labels hold without human validation. The false-negative risk is RocketQA's denoising problem; see [PT_N9B](PT_N9B_distractor_density_dataset.md) for the disclosed ambiguity rates.

## Unresolved research questions

1. **Within-triple density effect:** does accuracy fall with near-duplicate density when request, gold, K and context length are fixed? Answering this requires no new method. Every arm and E0 measure it.
2. **Beyond SFT:** does a candidate-normalised loss raise high-density large-K forced-choice accuracy beyond E1 and E1w?
3. **Kimi gap:** does any gain close part of the gap to Kimi K3.1 on hard discrimination? Only identical-item comparisons are valid, and no new Bedrock calls are allowed.
