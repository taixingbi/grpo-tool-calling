# Paper 1 — N8-B: research-gap review (tool discrimination under large candidate sets)

**Decision:** D-090.

**Verification:** every entry was checked on a primary or authoritative record in this session:
- arXiv abstract or HTML pages;
- Crossref DOI records;
- the OpenReview API;
- PMLR pages and PDF;
- ACL Anthology bib files;
- the BFCL blog and repository.

**Marking:**
- **Preprint:** no peer-reviewed venue was found.
- **‡:** the venue comes only from the arXiv comment line.

**Extends:** `PT_N7C_literature_novelty_review.md` (selective classification, calibration, open-set recognition, when-to-call).

## 1. Previously flagged citations: resolved

| Item | Resolution (source) |
|---|---|
| Chow 1970 | IEEE Trans. Inf. Theory 16(1):41–46, DOI 10.1109/TIT.1970.1054406 (Crossref) |
| Scheirer et al. 2013 | IEEE TPAMI 35(7):1757–1772, DOI 10.1109/TPAMI.2012.256 (Crossref) |
| Silla & Freitas | Data Min. Knowl. Discov. 22(1–2):31–72 (2011; online 2010), DOI 10.1007/s10618-010-0175-9 (Crossref) |
| MetaTool (arXiv:2310.03128) | **ICLR 2024 poster** (OpenReview). Not to be confused with a different "MetaTool … Meta-task Augmentation" submission. |
| ToolLLM (arXiv:2307.16789) | **ICLR 2024 spotlight** (OpenReview) |
| ToolACE (arXiv:2409.00920) | **ICLR 2025 poster** (OpenReview). The body includes non-tool-use dialogs; BFCL relevance 85.4 / irrelevance 83.8; irrelevance falls to 7.0 without multi-type data (ablation). |
| BFCL (Patil et al., ICML 2025, PMLR 267) | §3.1 / App. C.2 define **relevance** and **irrelevance** ("tools available but not invoked") categories (PMLR PDF); BFCL blog "Function Relevance Detection" |
| APIGen (arXiv:2406.18518) | App. B.3: 8,000 relevance-detection points were generated for training; the released 60k set lists only simple / multiple / parallel types |

## 2. Prior work by topic

### When to call vs which tool (re-verified)

| Work | What it establishes |
|---|---|
| MetaTool, ICLR 2024 | Separate awareness (call / no-call) and selection tasks, including a "similar choices" subtask (gold + most similar tools by embedding). Small open models: 44–73% zero-shot. Evaluation only. |
| When2Call, NAACL 2025 (2025.naacl-long.174, pp. 3391–3409) | Call / ask / refuse decision. No-call SFT data makes models over-conservative; RPO mitigates this. |
| Tools Inside-Out, arXiv:2612.35696 (21 Dec 2026, preprint; full HTML checked) | SFT dominates; DPO / GRPO add little. Hard-negative refusals: 500 examples with 3 unrelated tools + 1 look-alike (TF-IDF, LM-checked), target **no call**. **No per-K results**; relevance and irrelevance are not reported separately. Models: Llama-3.2-3B and Qwen2.5-3B / 7B. |

### Large candidate sets

| Work | Evidence |
|---|---|
| LongFuncEval, arXiv:2505.10570 (preprint) | Long-context models lose **7–85%** as the tool catalog grows |
| RAG-MCP, arXiv:2505.03275 (preprint) | Selection holds while the target sits within about the first 30 positions, is unstable at 31–70, and mostly fails beyond about 100. All tools in the prompt: 13.6% vs 43.1% with retrieval (qwen-max). |
| ToolRet, Findings of ACL 2025 (DOI 10.18653/v1/2025.findings-acl.1258) | General retrievers are weak on tools. A 200k contrastive training set (10 hard negatives each). |
| Less-is-More, arXiv:2411.15399 (DATE 2025 ‡) | Fewer offered tools → better function calling on edge models |
| Also | Toolshed (arXiv:2410.14594), Re-Invoke (Findings of EMNLP 2024), AnyTool (arXiv:2402.04253), Gorilla (arXiv:2305.15334), ToolSearcher (arXiv:2609.30906, NeurIPS 2026 ‡; RL with "category-constrained tool discrimination") |

### Confusable tools

| Work | Evidence |
|---|---|
| ToolScope, ACL 2026 (DOI 10.18653/v1/2026.acl-long.1573) | Redundant, overlapping tools reduce selection; merging and filtering the toolset gives +8 to +39% (it changes the tools, not the model) |
| *Which Metadata Matters for LLM Tool Selection in MCP?*, arXiv:2610.14334 (preprint) | 367k MCP tools; parameter-schema edits shift selection most; position effects |
| ToolBeHonest, EMNLP 2024 | The solvability judgement is the main error (abstention-side) |

### Contrastive / hard-negative training

| Work | Evidence |
|---|---|
| ToolRet-train | Softmax contrastive training for retrievers |
| COLT, CIKM 2024 (DOI 10.1145/3627673.3679847) | Semantic matching retrieves redundant tools; collaborative graph learning added |
| Tool2Vec, arXiv:2409.02141 (preprint) | Usage-based tool embeddings; small encoders; multi-label classification |
| ProTIP, arXiv:2312.10332 (preprint) | Contrastive progressive retrieval |
| **MagicSelector, arXiv:2607.17751 (preprint)** | A reranker with self-distilled hard-negative mining and point-wise + list-wise objectives "to enhance fine-grained discrimination among highly similar tools". **The closest method-level prior work for Hypotheses B / C.** |

### Listwise ranking

| Work | Evidence |
|---|---|
| RankGPT, EMNLP 2023 | LLM permutation reranking; distillation to small models |
| RankVicuna (arXiv:2309.15088) / RankZephyr (arXiv:2312.02724), preprints | Open listwise rerankers; RankZephyr is robust to initial order and list size |
| LiPO, NAACL 2025 | Alignment as learning-to-rank; DPO = list size 2 |
| ToolRerank, LREC-COLING 2024, pp. 16263–16273 | Hierarchy-aware tool reranking |

**Multi-objective post-training (N7-C):** Rewarded soups (NeurIPS 2023) and MODPO (Findings of ACL 2024).

## 3. Gap assessment

**Established (do not claim):**
- **Separating the two decisions:** call / no-call vs selection is separated in evaluation (MetaTool, When2Call, BFCL).
- **Hard negatives for abstention:** they improve abstention (Tools Inside-Out, When2Call, ToolACE ablation). RL adds little over SFT (Tools Inside-Out; our D-079 / D-088).
- **Large catalogs:** accuracy degrades with large catalogs (LongFuncEval, RAG-MCP). Retrieval and toolset curation help (ToolRet, Toolshed, ToolScope).
- **Retriever training:** contrastive and listwise training of tool retrievers and rerankers exists (ToolRet, COLT, MagicSelector).

**Appears open (narrowly; the search was not exhaustive):**
1. **Small generative selectors at controlled K:** a small *generative in-context selector* (1–3B) trained to separate confusable tools **inside a fixed K = 50–100 prompt**, evaluated with the call decision **held fixed**.
   - **Measures:** forced-choice discrimination and matched call rates.
   - **Prior work instead:** retrievers / rerankers, toolset editing, or abstention targets.
2. **Separated per-K evidence:** per-K evidence for small models that separates Decision 1 from Decision 2. Tools Inside-Out has no per-K results; LongFuncEval and RAG-MCP use large or API models.
3. **Calibration-controlled attribution:** attributing post-training gains with calibration-only controls. Our N7-A / N7-B results appear new as an *evaluation finding*.

**Not a gap:**
- the decomposition itself;
- hard-negative refusal training;
- RL vs SFT;
- listwise reranking as such;
- adding hard negatives with a positive gold tool for retrievers.

## 4. Implications for the hypotheses (detail in PT_N8_method_proposal.md)

| Hypothesis | Closest prior work | Gap status |
|---|---|---|
| A. Decision decoupling | MetaTool / When2Call (evaluation); Decision-Token (arXiv:2412.01130); probes (arXiv:2605.09252) | **Weak:** N7-B tests whether frozen decoupling helps beyond calibration. If not, training it is unmotivated. |
| B. Contrastive discrimination | ToolRet-train, COLT, MagicSelector (retrievers / rerankers) | **Moderate:** for small generative selectors with the call decision fixed |
| C. Listwise ranking | RankGPT / RankZephyr / LiPO, MagicSelector, ToolRerank | **Moderate:** a listwise objective over candidate names for a generative selector at large K; must beat SFT + calibration |
| D. Candidate-set-aware learning | LongFuncEval, RAG-MCP (degradation only) | **Moderate:** whether discrimination objectives keep their effect from K = 5 to 100 (a scaling question) |
