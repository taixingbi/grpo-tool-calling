# S0 — Research decision: skill-first tool routing and continual skill learning

**Decision:** D-096 (2026-12-26).
- **Phase:** research preparation only.
- **Not done in S0:** no GPU use, no node contact, no Bedrock calls, no skill optimization, no training, no annotation.
- **Not used:** confirm2 was not used for any optimization.

**Reports:**

| Topic | Report |
|---|---|
| Literature review | [S0_skill_optimization_literature_review](S0_skill_optimization_literature_review.md) |
| Comparison matrix | [S0_related_work_comparison_matrix](S0_related_work_comparison_matrix.md) |
| Skill definition | [S0_skill_definition_and_scope](S0_skill_definition_and_scope.md) |
| Research gaps | [S0_research_gap_analysis](S0_research_gap_analysis.md) |
| Cross-model transfer | [S0_cross_model_transfer_design](S0_cross_model_transfer_design.md) |
| Interference | [S0_skill_interference_analysis_plan](S0_skill_interference_analysis_plan.md) |
| Experiment design | [S0_controlled_experiment_design](S0_controlled_experiment_design.md) |
| Routing architecture | [S0_production_routing_architecture](S0_production_routing_architecture.md) |
| Data and contamination | [S0_dataset_and_contamination_plan](S0_dataset_and_contamination_plan.md) |
| Paper 2 | [S0_paper2_continual_skill_learning](S0_paper2_continual_skill_learning.md) |

## 1. Verified related-work inventory

- **About 120 works** across the 15 topics, each checked at a primary page by five literature agents.
- **10 load-bearing items** were re-fetched by an independent check:
  - all 10 exist;
  - one title was corrected (EFRE);
  - one arXiv id / date mismatch was flagged (2611.18624).
- **Many closest works are unreviewed 2026 preprints.** The search must be re-run before writing.

## 2. Closest competing methods

| For | Closest works |
|---|---|
| Paper 1 skill arm | **Prompt Optimization for Decision Models** (2612.23206, Dec 2026: per-option description optimization with six optimizers incl. GEPA / TextGrad; MetaTool; transfer to two other decision models); **A Single Rewrite Suffices** (2606.30775: error-driven skill-description optimization; pair editing adds < 0.5%); **JTPRO** (2604.19821); **VGCO** (2512.13860: xLAM, overlapping tools); **Skill++** (2611.00544); DRAFT; DOCSCHISEL |
| Skill vs post-training | **Spiegelhalter et al.** (2612.05231: small Qwen; LoRA beats prompting, GEPA not competitive); **Trace-Free+** (2602.20426: description rewriting additive to agent fine-tuning); GEPA vs GRPO; BetterTogether; mmGRPO |
| Transfer | PromptBridge; MetaSPO; GEPA's small → large transfer; DRAFT; Skill Transfer; DOCSCHISEL (backbone-dependent fields) |
| Paper 2 | SRT, GraphSkillAA, Skill-V, VaG, PID-gated adaptation, SkillGuard, ACE, EFRE, LifecycleSkillBench, EvoHarnessBench, ContinualSkillBench, MCPEvol-Bench |

## 3. Which proposed ideas already exist

All of the proposed mechanisms already exist:
- error-driven tool-description refinement;
- contrastive refinement of confused pairs (reported to add little);
- joint library optimization;
- dev-gated acceptance with history and rollback;
- structured routing cards;
- two-stage retrieval → selection;
- skill interference measurement for SKILL.md skills;
- continual skill creation, refinement and pruning with frozen weights.

Cross-model transfer of optimized descriptions also exists, with mixed results. Skill-vs-fine-tuning comparisons exist too, but not budget-matched and not for routing.

## 4. Remaining defensible research gaps

These gaps are empirical, not mechanisms ([gap analysis](S0_research_gap_analysis.md)):

| Gap | Content |
|---|---|
| **G1** | Controlled skill vs SFT vs GRPO vs skill + SFT for a 1.5B router, with a multi-axis budget and error-type attribution |
| **G2** | Transfer of skills from a base model to its own SFT / GRPO checkpoints, and across scale / family |
| **G3** | Per-tool transfer decomposition and subset re-optimization after a model change |
| **G4** | Per-edit interference, including NO_CALL leakage, in a dense near-duplicate catalogue |
| **G5** | Boundary test of "a single rewrite suffices" for small routers |
| **G6** | Which routing errors need post-training |

## 5. Recommended Paper 1 contribution

**Working direction:** *An empirical study of when skill optimization can replace, complement or not substitute for post-training in small-model tool routing.*

**Contribution:** a controlled, multi-axis-budget comparison (G1) of skill optimization and post-training on a frozen 1.5B router, against our existing SFT / GRPO / 7B / Kimi evidence. It adds:
- base → SFT and cross-model skill transfer (G2);
- per-edit interference ledgers (G4);
- error-type attribution of what skills cannot fix (G6).

No new optimizer is claimed. The literature (Spiegelhalter et al.; our own SFT +16.4 on confirm2) makes **"skills do not substitute for SFT at 1.5B" a plausible and publishable outcome**.

The completed post-training study (D-073 to D-095) is preserved. It becomes the post-training half of this comparison, not a discarded line.

## 6. Recommended Paper 2 contribution

**Working direction:** model-upgrade and tool-drift non-stationarity for a maintained routing-skill library, with request-level regression ledgers and library-level rollback.

Existing gating, rollback and pruning methods serve as baselines, together with the strong no-library and raw-trajectory baselines.

**Start conditions:**
- only after Paper 1's pilot shows a measurable skill effect;
- re-check the literature first: about 15 overlapping 2026 preprints exist.

## 7. Minimum viable skill-optimization pilot

Defined in [S0_controlled_experiment_design.md §7](S0_controlled_experiment_design.md).

- **Targets:** 1.5B base and 1.5B SFT (seed 42).
- **Feedback:** N_fb = 1,000 from a fresh feedback pool (2,183 unused train-region requests), with a disjoint acceptance slice.
- **Libraries:**

  | Library | What it is |
  |---|---|
  | L0 | original |
  | L1-std | structured, no feedback |
  | L1-len | length control |
  | L1-once | one error-driven rewrite |
  | L2-ind+gate | independent refinement with a gate |
  | L2-coord | coordinated contrastive refinement |
  | L3-apo | an established optimizer |

- **Rounds:** 4 rounds.
- **Evaluation:** UTRB-v1, joint and forced, plus GRPO checkpoints where informative.
- **Pass criteria** (registered before the optimization window): see §7 of the design.
- **Step 0 (CPU):** build and seal **confirm3** before any optimization.

## 8. Cross-model transfer design

- **Matrix:** a 7 libraries × 4 models matrix is proposed in [S0_cross_model_transfer_design.md](S0_cross_model_transfer_design.md).
- **Screen:** limited to L1-std / O_base / O_sft across base, SFT, 7B and Kimi (7 new cells, Kimi joint only).
- **Model-change policies:** keep / revert / subset-regress, for base → SFT.
- **Deferred:** O_7b, O_kimi and O_agn, until the screen shows an on-target gain.

## 9. Independent dataset availability

Counts are from `results/S0_pool_audit.json`.

- **Tool requests:** 704 independent evaluation-region requests; 85% have an in-library gold tool.
- **Genuine NO_CALL is the blocker:**
  - only 55 remain in the evaluation region;
  - confirm2 used the rest;
  - reserving all 320 independent genuine NO_CALL requests (55 eval + 265 train-region) gives a **balanced confirm3 of about 640 requests (3,200 items)**, comparable to confirm2.
- **Caveats:**
  - 667 of the eval-region tool requests were in the **archived Phase-2 SFT** (no Paper 1 model);
  - public datasets may be in Qwen / Kimi pretraining.
- **If the balanced set cannot be built**, skill results remain development-era evidence only.

## 10. Estimated GPU requirements (pilot)

- **Windows:** 3 gpu-node-1 maintenance windows, each ≤ 60 min, about **1.5 h of 7B downtime** in total:
  - W1: about 10 min;
  - W2: about 45 min;
  - W3: about 35 min.
- **Training:** 0 GPU-hours.
- **Shared 7B service:** about 65 min at 8 workers, with no downtime.
- **Deferred options:**
  - an optimizer loop on the shared 7B would need round-based windows (more downtime);
  - the architecture axis needs about 25 more minutes of window time.
- **A local Apple-silicon option** (M4, 32 GB) for the 1.5B loop would avoid downtime. Its throughput is unmeasured. Measuring it is GPU inference and was not done in S0.

## 11. Estimated frontier-model API costs

All costs use Kimi K3 list prices as a **proxy for K3.1, not billing**: $3.30 / M input, $16.50 / M output, measured about $7.50 per 1,000 UTRB decisions.

| Item | Estimate |
|---|---|
| Optimizer LM (Kimi K3.1): L1-std / L1-len / L1-once libraries + loops (about 1,700 calls) | $70–75 |
| Kimi as target: L1-std, O_base on UTRB-v1, joint (S2 cards raise input to about 2.5k tokens per item) | $55–70 |
| **Pilot total** | **about $125–145; requested cap $175** |
| Deferred: O_kimi on-target loop | about $300–500 |
| Deferred: Kimi pairwise interference matrix | about $45 |
| Deferred: Kimi architecture cells (k = 20) | about $5–8 |

No Bedrock use during the reservation window (2027-01-04 05:00Z – 01-05 06:30Z).

## 12. Scientific limitations and risks

1. **Novelty is empirical, not methodological.** The method space is occupied, and the closest work (Decision Models, Dec 2026) is 12 days old. More may appear before writing.
2. **The prior evidence favours fine-tuning for small models.** A null result is likely and must be reportable.
3. **Format shift for SFT checkpoints:**
   - R_skill / S2 is out of distribution for models trained on R_name;
   - SFT-side results conflate content with format;
   - L1-std is the control.
4. **Length and supervision confounds** are handled by L1-len, L1-gen / L1-std, L2-shuffle and N_fb curves. Each still leaves residual assumptions, such as whether the padding is truly non-discriminative.
5. **Optimizer = Kimi** is also a target model, so the self-optimization cell is excluded. Optimizer strength may favour large targets (H2 confound).
6. **The UTRB-v1 NO_CALL convention** (D-095 reversal) can make NO_CALL-related skill gains benchmark-specific. confirm3 uses genuine NO_CALL only for this reason.
7. **confirm2 is not independent for skill methods.** confirm3's NO_CALL draws on train-region (template-hash) requests. These are independent by every overlap check, but the region convention is bent; this is disclosed.
8. **Automated semantic-preservation checks** are automated; there is no human validation. Leakage checks are lexical.
9. **Vendor drift:** the Kimi version can change between cells, so they are batched and logged.
10. **Public-data pretraining contamination** cannot be audited.
11. **Paper 2 overlap** is heavy and fast-moving.

## 13. Recommendation

**CONDITIONAL GO** for the Paper 1 minimum viable skill pilot, as an empirical study. **NO-GO** for Paper 2 experiments at this stage (literature only).

**Conditions for the pilot:**
1. Explicit approval of:
   - (a) the CPU step P0: confirm3 build and seal, feedback / acceptance sets, R_skill renderer, preservation / leakage checks, tests;
   - (b) three gpu-node-1 windows of ≤ 60 min each;
   - (c) a Bedrock cap of **$175**;
   - (d) Kimi K3.1 as the single optimizer LM.
2. confirm3 sealed (sha256 manifest, guard) **before** any optimization run. If a balanced set of about 600 requests cannot be built, the blocker is reported and confirmation is deferred.
3. Pass criteria and contrasts registered in a freeze file before W2.
4. Framing as an empirical study; no mechanism-novelty claim.
5. A literature re-check before the freeze.

## 14. Commits and push status

- `faf28de`: all S0 reports, the pool audit (code + counts), tests and documentation updates. Pushed to `origin/main`.
- This follow-up commit records the hash. Pushed.
- **bedrock-runtime:** unchanged in S0 (no Bedrock calls, no config change).
