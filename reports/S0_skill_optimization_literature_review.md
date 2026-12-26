# S0 — Skill optimization literature review (verified, 2026-12-26)

**Decision:** D-096. **Scope:** the 15 topics of the S0 brief. Topic 15 (retrieval-augmented tool routing) is also covered in [S0_production_routing_architecture.md](S0_production_routing_architecture.md). The comparison matrix is in [S0_related_work_comparison_matrix.md](S0_related_work_comparison_matrix.md) and the gap analysis in [S0_research_gap_analysis.md](S0_research_gap_analysis.md).

## How this was verified

**Who checked:** five research agents, each covering a topic group, plus one independent spot-check of the 10 most load-bearing items.
- Every entry was checked against a **primary page**: arXiv abstract or HTML, ACL Anthology, OpenReview / ICLR virtual site, PMLR, NeurIPS proceedings, the official GitHub, or the vendor's own engineering post.
- Titles, first authors, first-version dates and venue fields come from those pages.
- Reported numbers are the authors' own. **Nothing was reproduced.**
- No earlier list of titles or arXiv ids was trusted without opening the page.

**Status labels:**

| Label | Meaning |
|---|---|
| **V** | verified: abstract page, and the full text where noted |
| **V-abs** | abstract only; method details beyond the abstract are not checked |
| **P** | seen only in search results or secondary pages; must be opened before citing |
| **U** | unverified |

**Venue notes:**
- A venue marked *(arXiv comment)* is the authors' claim on arXiv, not a proceedings check.
- Venues remembered for Voyager, Reflexion, AWM and ASI are **not** confirmed (their arXiv pages list none).

**Spot-check (independent fetch of 10 pages, all exist):** Prompt Optimization for Decision Models (2612.23206), Skill++ (2611.00544), Spiegelhalter et al. (2612.05231), Trace-Free+ (2602.20426), VGCO (2512.13860), LifecycleSkillBench (2611.39662), Lost in Implicit Routing (2610.18522), GEPA (2507.19457), Skill Transfer (2611.18624), EFRE (2610.11373).
- **Corrections:**
  - EFRE's title is "From a Prompt to Repertoires: Evolving Functional REpertoires Enable LLM Continual Learning".
  - 2611.18624 shows v1 dated 17 Sep 2026 despite its November id. Confirm the listing before citing a date.
  - 2612.23206 names its decision model "Jev 1.14", a model we do not recognise. It is reported as stated.

**Caveat on recency:** many of the closest works are single-version 2026 preprints without peer review. **The search must be re-run immediately before any manuscript is written.**

---

## 1. Automatic prompt optimization (APO) — established

| Work | Id / venue | Target; method; feedback | Weights | Status |
|---|---|---|---|---|
| APE (Zhou et al.) | 2211.01910; ICLR 2023 | instruction; propose a pool → score → select; scalar | none | V |
| GrIPS (Prasad et al.) | 2203.07281; EACL 2023 *(arXiv comment)* | phrase-level edit search; scalar | none | V (metadata) |
| OPRO (Yang et al.) | 2309.03409; ICLR 2024 | instruction; meta-prompt of (solution, score) history; scalar | none | V |
| DSPy (Khattab et al.) | 2310.03714; ICLR 2024 spotlight | whole programs (demos, instructions, optional fine-tuning); BootstrapFewShot | optional | V |
| MIPRO / MIPROv2 (Opsahl-Ong et al.) | 2406.11695; EMNLP 2024 *(arXiv comment)* | per-module instructions and demos; Bayesian surrogate; scalar | none | V |
| SIMBA (DSPy) | DSPy docs only (no paper) | mini-batch ascent; self-reflective rules / demos | none | V (docs) |
| PromptAgent, PromptWizard, SAMMO | 2310.16427 (ICLR 2024); 2405.18369; 2404.02319 | MCTS with error reflection; critique-and-synthesize; structure-aware search | none | V |
| p1: "Better Prompt Optimization with Fewer Prompts" | 2604.08801 | PO works only when between-prompt variance dominates; select high-variance items | none | V-abs |
| NPO, Naive Prompt Optimization | 2608.27266; NeurIPS 2026 workshop | single-lineage teacher revision; matches GEPA with fewer rollouts; GRPO still wins on some tasks; prompts transfer within a family | none | V-abs |
| Surveys | 2502.16923 (EMNLP 2025); 2502.11560 | APO taxonomies | — | V |

## 2. Textual-gradient optimization — established

| Work | Id / venue | Notes | Status |
|---|---|---|---|
| ProTeGi / APO (Pryzant et al.) | 2305.03495; EMNLP 2023 *(arXiv comment)* | natural-language "gradients" from error minibatches, edit, beam + bandit selection; **the ancestor of error-driven critique → edit → select** | V |
| TextGrad (Yuksekgonul et al.) | 2406.07496; *Nature* 639 (2025) | backpropagates textual critiques through a graph of text variables | V |
| Trace / OptoPrime (Cheng et al.) | 2406.16218; NeurIPS 2024 | the optimizer sees execution traces | V |
| LLM-AutoDiff (AdalFlow) | 2501.16673 | gradients only on error-prone samples | V (venue U) |

## 3. Evolutionary prompt optimization — established

| Work | Id / venue | Notes | Status |
|---|---|---|---|
| EvoPrompt (Guo et al.) | 2309.08532; ICLR 2024 | GA / DE operators run by an LLM | V |
| Promptbreeder (Fernando et al.) | 2309.16797; ICML 2024 (PMLR 235) | self-referential mutation prompts | V |
| **GEPA** (Agrawal et al.) | 2507.19457; **ICLR 2026 Oral** | reflection on trajectories plus a Pareto frontier. Reported: beats GRPO by 6% on average (up to 20%) with up to 35× fewer rollouts; **loses on AIME**; budgets not matched (24k GRPO rollouts vs 1.8k–7k plus a reflection LM). Qwen3-8B-optimized prompts transfer to GPT-4.1-mini (+9.0 aggregate) | V (full text) |
| MASS, Optimas | 2502.02533; 2507.03041 (both ICLR 2026 *(arXiv comment)*) | multi-agent topology plus prompts; component-local rewards aligned to the global metric | V |

## 4. Automatic tool-description optimization — established, and close to our setting

| Work | Id / venue | Notes | Status |
|---|---|---|---|
| Tool Documentation Enables Zero-Shot Tool Usage (Hsieh et al.) | 2308.00675 | docs-only zero-shot ≈ few-shot | V |
| EASYTOOL (Yuan et al.) | 2401.06201; NAACL 2025 | LLM-condensed unified tool instructions, no feedback loop | V |
| **DRAFT** (Qu et al.) | 2410.08197; ICLR 2025 *(arXiv comment: Oral)* | per-tool explore → learn → rewrite loop. **Cross-model:** GPT-4o-revised docs improve GPT-4o-mini and Llama-3-70B; Llama-revised docs also help | V |
| PLAY2PROMPT (Fang et al.) | 2503.14432; ACL 2025 Findings | label-free tool play refines docs and examples | V |
| Joint instruction + tool-description optimization (Wu, Meij, Yilmaz) | ACL 2025 Findings, pp. 22361–22373 | joint refinement for efficiency; StableToolBench, RestBench | V |
| **VGCO** (Li et al.) | 2512.13860; AAAI 2026 workshop | hierarchical LLM editors over **hundreds of overlapping tools**, xLAM top-100 knowledge base; Claude 3.5: raw 32.5 → DRAFT 56.3 → VGCO 61.0. "Generalization across LLMs" means **separate runs per model, not transfer** | V |
| **Trace-Free+** (Guo et al.) | 2602.20426, preprint | a *trained* rewriter (Qwen3-4B, SFT). The abstract reports "complementary gains on top of agent fine-tuning" (Qwen3-4B base vs fine-tuned) and use on GPT-4.1 / Claude / Gemini. Budgets not matched | V |
| **JTPRO** | 2604.19821; ACL 2026 Findings *(journal ref)* | joint reflective optimization of the global prompt and tool schemas. Edited 55 / 500 ToolACE tool descriptions with disambiguation cues; intra-group cosine 0.668 → 0.502; includes "none" | V (full text) |
| **A Single Rewrite Suffices** (Zhou et al.) | 2606.30775, preprint | error-driven (FP / FN / TP) skill-description optimization for skill routing. One rewrite gives about the full gain (ToolBench +4.45 vs +4.65 F1 for 10 rounds). **"Dual editing of confused pairs" adds < 0.5%.** No NO_CALL, no transfer, 9 production skills | V (full text) |
| DOCSCHISEL (Lu et al.) | 2608.10037 | field-level add / remove / refine. **12 of 17 documentation fields change effect direction across GPT-4o, GLM-5 and Claude Haiku 4.5**, so no fixed documentation generalizes | V |
| AT-AT (Ravichandran et al.) | 2610.34679 | offline optimization of shared tool descriptions and implementations from traces; τ²-bench, enterprise MCP | V-abs |
| PA-Tool (Lee et al.) | 2510.07248; ACL 2026 *(arXiv comment)* | **adapts tool names to small models** ("peakedness") instead of training; up to +17% on MetaTool / RoTBench | V-abs |
| MCP description smells | 2602.14878; 2602.18914 | 97.1% of 856 MCP tools have a smell. Augmentation gives a median +5.85 pp but **regresses 16.67% of cases**; standard-compliant descriptions are chosen 72% of the time | V-abs |
| Attacks: ToolTweak, TSA, Ask2Attack, CORSA | 2510.02554; 2610.33182; 2612.40575; 2610.08098 | the same optimization surface used adversarially; edits **transfer across models**. A safety risk for self-editing skill libraries | V-abs |

## 5. Contrastive tool / skill description refinement — exists

- **Prompt Optimization for Decision Models** (Bodner, 2612.23206, 14 Dec 2026; code public):
  - each option description is an optimizable field;
  - feedback names the chosen option, the correct option and both descriptions;
  - six optimizers under a shared budget (MIPROv2, GEPA, TextGrad, Trace, ReAPO, FAPO);
  - datasets include MetaTool (199 overlapping tools; up to +15.6);
  - gains "carry over to two other decision models";
  - no small open LM, no fine-tuning comparison, interference not measured, one run per optimizer;
  - **the closest prior work to Paper 1's skill arm.** V (full text).
- **AvaTaR** (2406.11200; NeurIPS 2024): a comparator reasons over positive and negative examples to optimize tool-use prompts. V.
- **Skill++** (2611.00544): rewrites each new skill's name and description to differ from its nearest predecessor ("routing interference"; class-incremental framing). 76.3% vs 36.4% full selection at 731 skills; 5 LLM routers. V.
- A Single Rewrite Suffices and JTPRO (§4): pair-contrastive editing has been tested and found to add little in one production setting and on ToolBench.

## 6. Agent skill learning and skill libraries — established

| Work | Id | What is learned | Status |
|---|---|---|---|
| Voyager | 2305.16291 | executable code skills, embedding retrieval | V |
| Reflexion | 2303.11366 | verbal reflections (per task) | V |
| ExpeL | 2308.10144; AAAI-24 | insights with ADD / EDIT / UPVOTE / DOWNVOTE and deletion at zero | V |
| CoALA | 2309.02427; TMLR 2024 | framework: skills = procedural memory | P |
| AWM | 2409.07429 | NL workflows from trajectories (offline / online) | V-abs |
| AutoManual | 2405.16247; NeurIPS 2024 | rule system compiled into a manual | P |
| ASI | 2504.06821 | execution-verified programmatic skills; skills updated when sites change | V |
| SkillWeaver | 2504.07079 | skill APIs; strong → weak transfer (up to +54.3%) | V |
| Dynamic Cheatsheet | 2504.07952 | evolving memory, full rewrites | V |
| **ACE** | 2510.04618; ICLR 2026 | playbooks with incremental delta updates; names **brevity bias** and **context collapse** | V |
| Memento, Agent KB, ReasoningBank | 2508.16153; 2507.06229; 2509.25140 | case banks; a cross-framework KB with a disagreement gate; strategy memories | P |
| Anthropic "Agent Skills" | engineering post, 16 Oct 2025 | SKILL.md with progressive disclosure; open standard (Dec 2025) | V |
| **SkillsBench** | 2602.12670 | curated skills +16.6 pp; **self-generated skills ≈ no benefit**; focused skills beat exhaustive ones | V |
| Trace2Skill, AFTER, Skill-as-Pseudocode, SkillOps | 2603.25158; 2606.23127; 2605.27955; 2605.13716 | consolidation; procedural memory with cross-model settings; typed contracts; library health | V / V-abs |
| Surveys | 2607.10113 (TMLR 2026); 2605.07358; 2606.11435; 2501.07278 (TPAMI) | lifecycle taxonomies | V |

## 7. Cross-model prompt transfer — partly established, and mixed

**Positive transfer:**
- RLPrompt (2205.12548): gibberish prompts transfer.
- GEPA: Qwen3-8B → GPT-4.1-mini.
- MetaSPO (2505.09666; NeurIPS 2025 *(arXiv comment)*): Llama-3.2-3B → Qwen2.5-7B, at about 5 points below optimizing on the target.
- DRAFT; Trace-Free+.
- NPO: within a family.

**Negative or pair-dependent transfer:**
- **PromptBridge** (2512.01420): names "Model Drifting".
- **Mind Your Format** (2401.06766; ACL 2024 Findings): the best template "does not transfer", even within a family.
- **FormatSpread** (2310.11324; ICLR 2024): format performance "correlates only weakly across models".
- **Chess PO benchmark** (2610.00416): 31 of 49 cross-model pairs positive, 16 negative; the largest native gain degraded 5 of 7 other models.
- **DOCSCHISEL:** backbone-dependent documentation fields.

## 8. Model-specific prompt optimization — established

- **MAPO** (EMNLP 2023 Findings, Anthology 2023.findings-emnlp.215): "different prompts should be adapted to different LLMs"; the optimizer is trained, the task LM frozen. V.
- **PA-Tool:** per-model tool-name adaptation. V-abs.
- **OPRO:** best instructions differ by scorer. V.
- **POSIX** (2410.02185; EMNLP 2024 Findings): sensitivity does not shrink reliably with scale. V.

## 9. Prompt robustness under model upgrades — emerging

| Work | Id / venue | Notes | Status |
|---|---|---|---|
| ChatGPT behaviour over time (Chen, Zaharia, Zou) | 2307.09009 | GPT-3.5 / 4 March vs June 2023 drift | V (HDSR venue secondary) |
| Why is my prompt getting worse? (Ma, Yang, Kästner) | 2311.11123 | regression testing for evolving LLM APIs | V (venue U) |
| MUSCLE (Echterhoff et al.) | 2407.09435 | **negative flips** after base-model updates; compatibility adapters (parametric) | V |
| Prompt Migration (Tripathi et al.) | 2507.05573 | industry case study | V |
| Hierarchical prompt translation across foundation models | ICLR 2026 workshop | separates semantic vs model-specific layers: **semantic directives transfer, schema / format needs adaptation** | V (virtual page) |
| PUMA | 2601.12034; AAAI 2026 *(arXiv comment)* | soft-prompt migration across upgrades | V |
| Aging of Prompt Engineering Techniques | 2608.24641; ICSME 2026 | structured prompting gains shrink or reverse on newer models | V |
| Item-level regressions in API migrations | 2608.17719 | up to 8.3% of items reliably regress while the aggregate rises (50 runs per item) | V-abs |

## 10. Continual skill learning — crowded in 2026

- **Benchmarks:**
  - SkillLearnBench (2604.20087): self-feedback alone causes recursive drift.
  - **ContinualSkillBench** (2608.03874): context plus feedback **without a library ≈ an explicit library** on average.
  - **SkillEvolBench** (2605.24117): raw trajectories often beat distilled skills.
  - EvoHarnessBench (2609.04280): harness expansion degrades solved tasks.
  - **LifecycleSkillBench** (2611.39662): environment changes with affected and unaffected tasks.
  - C2A (2611.40555); Continual Orchestration Bench (2612.00604).
  - All V or V-abs.
- **Methods:**
  - **EFRE** (2610.11373): a repertoire instead of one prompt; reports forgetting of sequential PO.
  - SkillAdam (2609.08944); MASkills (2609.02094; EMNLP 2026 Findings); Skill++.
  - All V-abs.

## 11. Skill interference and regression — measured in 2026

- "More Skills, Worse Agents? Skill Shadowing…" (2605.24050): up to −21% at 202 skills; shadowing (wrong selection) dominates and context overhead is about 0.
- **Lost in Implicit Routing** (2610.18522): skill-load recall 73.6% → 27.4% with 1,000 distractor skills ("semantic interference from descriptions").
- **SkillClash** (2610.25064): co-loaded same-task skills are followed 61–62% vs 93–99% alone ("takeover"); 7 models.
- **The Regression Tax** (2607.22520): per-task regressions; the best skills win by regressing less.
- "Dissecting In-Context Continual Learning…" (2612.16519): **negative transfer from obsolete context** in all 20 LLMs tested.
- All V.

## 12. Feedback-driven agent adaptation — established

ExpeL, Reflexion, ACE, Dynamic Cheatsheet, AWM, SkillWeaver.

**Gated adaptation:**
- **Pre-commit gating (VaG)** (2608.05810): contamination chains; late removal recovers little.
- **SRT** (2611.36802): a per-skill versioned regression suite with commit / repair / rollback.
- **Skill-V** (2610.11781): non-regression replay.
- **GraphSkillAA** (2609.20455): local and global gates with rollback.
- **PID-gated continual prompt adaptation** (2610.16129): rollback under noisy feedback.
- **SkillGuard** (2605.10990): skill drift as contract violation; repair success 10 → 78%.
- All V or V-abs.

## 13. Non-parametric continual learning

- **HippoRAG 2** (2502.14802; ICML 2025): "non-parametric continual learning" of facts. P.
- **Memento:** frozen LLM plus a case bank. P.
- **Evo-Memory** (2511.20857): streaming memory benchmark. V-abs.
- **StreamBench** (2406.08747; NeurIPS 2024 D&B). V.

## 14. Reinforcement learning for prompt / skill optimization

- **Optimizer-side RL (task model frozen):**
  - RLPrompt;
  - TEMPERA (2211.11890);
  - PRewrite (2401.08189, venue U);
  - BPO (2311.04155; ACL 2024);
  - TAPR (2607.28657);
  - **CAPO / DCAPO** (2608.16068): constraint-aware system-prompt optimization; a GRPO-trained rewriter with the agent frozen; tool-use constraints.
  - MAPO's optimizer (SFT + RL).
- **Task-model RL combined with PO:**
  - **mmGRPO** (2508.04660; CAIS 2026 *(arXiv comment)*): +11% over the post-trained LM, +5% over PO alone.
  - **BetterTogether** (2407.10930; EMNLP 2024): PO + LoRA beats each alone (up to +60% / +6%) on 7–8B models; budgets not matched.
- **Terminology for this project:** iterative text refinement (accept / reject on dev) is **search**, not RL. It will be called RL only if a policy is trained on a reward.

## 15. Retrieval-augmented tool routing

- **Retrievers and pipelines:**
  - Gorilla (2305.15334; NeurIPS 2024);
  - ToolLLM / ToolBench (2307.16789; ICLR 2024);
  - COLT (2405.16089);
  - Re-Invoke (2408.01875);
  - ToolGen (2410.03439);
  - Toolshed (2410.14594);
  - ToolRet (2503.01763; ACL 2025 *(arXiv comment)*);
  - RAG-MCP (2505.03275);
  - ScaleMCP (2505.06416);
  - MCP-Zero (2506.01056).
- **Near-duplicate tools:**
  - **ToolScope** (2510.20036; ACL 2026 *(arXiv comment)*): merges redundant tools;
  - ToolSearcher (2609.30906): RL for similar-tool discrimination;
  - MagicSelector (2607.17751);
  - Cartograph (2609.30293): confusable-cluster diagnostics;
  - SkillRouter (2603.22455).
- **Call / NO_CALL:**
  - **When2Call** (2504.18851; NAACL 2025): already a data source here;
  - "To Call or Not to Call" (2605.18882);
  - DiaFORGE (2507.03336).
- All V or V-abs, except where marked in the matrix.

## Direct comparisons of prompt or skill optimization with fine-tuning

| Study | Setting | Finding | Budget matching |
|---|---|---|---|
| **Spiegelhalter, Franke, Hutter** (2612.05231; NeurIPS 2026 workshop) | Qwen3 0.6B / 1.7B / 4B; 17 narrow tasks incl. **4 function-calling**; ≤ 200 labels | LoRA overtakes ICL at about 50 labels; **GEPA "not competitive"** | explicitly unmatched (135 LoRA runs vs 20 GEPA evaluations) |
| GEPA vs GRPO | Qwen3-8B, 6 tasks | GEPA +6% on average; loses on AIME | not matched |
| BetterTogether | 7–8B; QA, math, classification | PO + FT beats each | not matched |
| mmGRPO | compound programs | PO + GRPO beats each | — |
| Trace-Free+ | Qwen3-4B base vs fine-tuned, tool use | description rewriting adds on top of agent fine-tuning | not matched |
| Small Models, Big Tasks (2504.19277; EASE 2025) | small LMs, function calling | zero-shot < few-shot < fine-tuned | — |
| Tools Inside-Out (2612.35696) | Llama-3.2-3B, BFCL | SFT gives most of the gain; hard-negative "look-alike → no call" data | — |
| Mosbach et al. (2305.16938; ACL 2023 Findings) | ICL vs FT, fair comparison | similar generalization | matched examples |

**For a 1.5B router, the prior evidence favours fine-tuning over prompt optimization.**

## What this review changes for the project

1. The **method** space is occupied: error-driven, contrastive, validation-gated description optimization exists (Decision Models, JTPRO, VGCO, DRAFT, A Single Rewrite, Skill++). So does skill-library maintenance with gates and rollback (SRT, GraphSkillAA, Skill-V, VaG, PID-gated, SkillGuard).
2. What remains is mainly **empirical and comparative**; see [S0_research_gap_analysis.md](S0_research_gap_analysis.md).
3. The existing SFT, GRPO and frontier evidence (D-073 to D-095) is an **asset** most of these papers lack.
