# S0 — Research gap analysis

**Decision:** D-096. This analysis is based on [S0_skill_optimization_literature_review.md](S0_skill_optimization_literature_review.md) and the [comparison matrix](S0_related_work_comparison_matrix.md).

**Rule used here:** an idea counts as **existing** if a verified paper implements it in an equivalent setting. It counts as an **empirical gap** if the mechanism exists but the specific controlled measurement does not. It counts as a **potentially novel mechanism** only if no verified paper proposes it. A gap is not proof of absence. The search must be repeated before writing.

## 1. Which proposed ideas already exist

| Proposed idea (from the roadmap brief) | Status | Closest verified work |
|---|---|---|
| Error-driven refinement of tool descriptions | **exists** | ProTeGi (ancestor); DRAFT; VGCO; DOCSCHISEL; A Single Rewrite Suffices; JTPRO |
| Contrastive refinement of frequently confused tool pairs | **exists, and was reported as adding little** | Decision Models (chosen-vs-correct feedback); A Single Rewrite Suffices (dual pair editing < 0.5%); JTPRO (disambiguation cues); Skill++ (differentiate from nearest predecessor); AvaTaR |
| Joint / coordinated skill-library optimization | **exists** | Decision Models (all options); JTPRO (instruction + tools); GEPA (multi-module) |
| Accept / reject on dev; modification history; rollback | **exists** | GEPA, DRAFT (termination); SRT, GraphSkillAA, Skill-V, VaG, PID-gated (continual) |
| Structured routing skills (use when / do not use / distinguish) | **largely exists** | MCP smell rubrics (purpose, guidelines, limitations); DOCSCHISEL fields; Anthropic Skills metadata |
| Two- / three-stage routing (gate → retrieval → select) | **standard** (retrieve → select); call gates studied separately | Gorilla, ToolLLM, RAG-MCP, MCP-Zero, Toolshed; When2Call; the Baseline P1-E hybrids and our N7 / N8 decoupling |
| Skill optimization vs fine-tuning | **exists, not matched and not for routing** | Spiegelhalter et al. (small Qwen; FT wins); GEPA vs GRPO; BetterTogether; mmGRPO; Trace-Free+ (additive) |
| Cross-model transfer of optimized descriptions | **partly exists, mixed results** | DRAFT (positive, large models); Trace-Free+; GEPA (small → large); MetaSPO; PromptBridge / DOCSCHISEL / Mind Your Format (drift) |
| Skill interference | **measured for SKILL.md skills** | Skill Shadowing, Lost in Implicit Routing, SkillClash, Regression Tax, Skill++ |
| Continual skill learning with frozen weights | **crowded (2026)** | ACE, EFRE, SkillLearnBench, ContinualSkillBench, LifecycleSkillBench, EvoHarnessBench, SkillGuard, SRT |
| Calling iterative text refinement "RL" | **not adopted** | it is search; RL applies only to trained optimizers (RLPrompt, DCAPO) |

**Plain conclusion:**
- **No proposed optimization mechanism is new.**
- **A new algorithm is not recommended.** Only a small, well-motivated variant (§3) is worth considering, and even that is a hypothesis, not a claim.

## 2. Remaining defensible gaps (empirical)

| # | Gap | Why it is not covered | Our asset |
|---|---|---|---|
| **G1** | **Controlled skill-vs-post-training comparison for a ~1.5B router** under a multi-axis budget: skill optimization vs SFT vs GRPO vs skill + SFT, on one routing benchmark, with error-type attribution | Spiegelhalter et al.: generic tasks, unmatched budgets, no GRPO. GEPA: 8B, no tools. Trace-Free+: 4B, not routing, no RL. Decision Models: no open LM and no fine-tuning | 30 frozen methods; SFT / GRPO / hard-negative checkpoints with seeds; UTRB-v1 and confirm2 results; forced-choice decomposition (N7) |
| **G2** | **Transfer of routing skills to the model's own SFT / GRPO checkpoints** (base → SFT) and across scale / family (1.5B → 7B → Kimi), in both directions | Trace-Free+ evaluates base vs fine-tuned with descriptions optimized for neither. No verified paper optimizes on a base model and tests its own post-trained checkpoint | the same items under R_name for all four models (D-094 / D-095) |
| **G3** | **Per-tool decomposition of transfer and "re-optimize a subset" after a model change**: which skills keep, lose or reverse their gain, whether this is predictable from source-model statistics, and the cost of subset vs full re-optimization | PromptBridge transfers whole prompts; the workshop paper splits only semantic vs format layers; Skill Transfer repairs strong → weak for agents | per-item regression ledgers; density / ambiguity annotations (D-093) |
| **G4** | **Per-edit interference in a dense near-duplicate catalogue, including NO_CALL leakage** | Decision Models says it does not measure interference. A Single Rewrite reports aggregates. SKILL.md interference papers do not optimize descriptions per edit | density70 near-duplicate structure; genuine vs constructed NO_CALL conventions (D-095) |
| **G5** | **Boundary condition of "a single rewrite suffices / pair editing doesn't help"** for small routers and dense near-duplicate catalogues | That paper used 9 skills and ToolBench placeholder descriptions, with an unnamed large router | UTRB-v1 near-duplicate density; 1.5B vs 7B vs Kimi |
| **G6** | **Which routing errors need post-training**: text-fixable vs scope-overlap vs capacity errors | A Single Rewrite has a train-validation diagnostic; Lovering et al. use an information-ceiling framing. Neither compares with SFT | the forced-choice / joint split (N7); SFT − base +16.4 confirmed on confirm2 |

## 3. Potentially novel mechanisms (hypotheses only; not claimed)

- **Model-change-aware partial re-optimization.** Re-optimize after a model change only those skills whose *source-model* gain was large, or whose wording interacts with format-sensitive fields, such as exclusions that raise NO_CALL. Then measure the cost-accuracy frontier against full re-optimization.
  - **Prior work:** PromptBridge (whole-prompt mapping) and Skill Transfer (graph-diff repair, strong → weak) are the closest.
  - **Status:** a selection rule, not a new optimizer. Novelty is modest and depends on G3's outcome.
- **Interference-gated library acceptance.** Accept an edit only if exposed-item regressions and NO_CALL leakage stay within budget.
  - **Prior work:** this resembles GraphSkillAA's local + global gates and SRT.
  - **Status:** an application of existing gating to routing, not a new mechanism.

## 4. Is there a meaningful gap at all?

**For Paper 1, yes, but it is empirical.**
- A controlled, multi-axis-budget study (G1) with checkpoint transfer (G2) and per-edit interference (G4) on a single routing benchmark is not in the verified literature.
- The prior evidence leans against skill-first optimization at 1.5B, which makes the study informative in either direction.
- It should be framed as an **empirical study**, not a method paper.

**For Paper 2, a narrow gap may remain:** model-upgrade non-stationarity of a maintained skill library, with request-level regression ledgers. This field changes monthly; see [S0_paper2_continual_skill_learning.md](S0_paper2_continual_skill_learning.md).

**What is not a gap:**
- a new contrastive description optimizer;
- skill-library gates and rollback;
- structured skill templates;
- two-stage routing.

None of these should be claimed.
