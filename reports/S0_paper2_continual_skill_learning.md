# S0 — Paper 2 foundations: continual skill learning in non-stationary agent environments

**Decision:** D-096. Literature and dataset investigation only. **No Paper 2 experiment has been started.** This working direction supersedes the earlier Paper 2 plan ("Online Continual Learning for Tool Routing", [PAPER2_roadmap.md](PAPER2_roadmap.md)) only once approved. That plan stays archived as it is.

## 1. Working direction

A deployed agent with a **frozen model** maintains a skill library. It:
- creates skills, refines them, resolves interference and removes obsolete ones;
- does this from feedback, while tools, user requests, workflows / knowledge and **the model itself** change.

Model parameter updates are a secondary direction, only after skill-level adaptation shows measurable limits.

## 2. What already exists (verified; see the review §10–13)

| Component | Already covered by |
|---|---|
| Skill creation / refinement with frozen weights | Voyager, ExpeL, AWM, ASI, SkillWeaver, ACE, Dynamic Cheatsheet, Trace2Skill, SkillAdam, EFRE |
| Incremental vs whole-rewrite updates; context collapse | ACE; LifecycleSkillBench (patches beat whole-state rewriting); SkillAdam |
| Interference as the library grows | Skill Shadowing, Lost in Implicit Routing, SkillClash, Skill++ (class-incremental routing), EvoHarnessBench (retention), Regression Tax |
| Validation gates, regression suites, rollback | **SRT** (per-skill suites, commit / repair / rollback), **GraphSkillAA** (local + global gates), Skill-V, VaG, PID-gated adaptation, SkillGuard (drift → repair) |
| Obsolete-skill removal | ExpeL deletion; MASkills pruning; negative transfer from obsolete context (2612.16519) |
| Non-stationary benchmarks | tool change: MCPEvol-Bench, ProEvolve, ToolEVO / ToolQA-D, SchemaShield-Lite (interface drift). Policy / fact change: LifecycleSkillBench, C2A, Continual Orchestration Bench. Task streams: ContinualSkillBench, SkillLearnBench, SkillEvolBench, StreamBench, LifelongAgentBench, Evo-Memory |
| Static cross-model transfer of skills | SkillWeaver, Trace2Skill, AFTER, VaG, SkillsBench, SkillClash, Skill Transfer |

**Strong negative baselines Paper 2 must include:**
- **ContinualSkillBench:** context plus feedback with no library ≈ an explicit library, on average.
- **SkillEvolBench:** raw-trajectory reuse often beats distilled skills.
- **SkillsBench / SkillLearnBench:** self-generated skills give little benefit, and self-feedback drifts.

## 3. Remaining gap (narrow; re-check before writing)

| Candidate gap | Status |
|---|---|
| **A model upgrade as a non-stationarity event for a maintained skill library**. Which skills become redundant, harmful or still useful after the backbone changes? Is the validation suite still valid? Is the right move re-validation, pruning or re-optimization? | not found in the verified literature. LifecycleSkillBench and EvoHarnessBench vary facts / tools / policies / harness, **not the model**. Prompt-migration work (PromptBridge, Aging of Prompt Engineering, item-level API-migration regressions) covers prompts, not maintained libraries |
| Several shift types in one stream (tool drift + query shift + model upgrade) under one regression / rollback protocol | thin; benchmarks isolate one axis |
| Library-level, cross-skill regression accounting over a stream (a request-level "correct before → wrong after" ledger, library-level rollback) | SRT notes that per-skill contracts do not compose. Thin |
| A skill-first vs parametric update decision rule ("when to post-train") driven by the error types skills cannot fix | open. It links to Paper 1 G6 |

**Most defensible framing:** model-upgrade non-stationarity of skill libraries, measured with request-level regression ledgers, in a deterministic tool-routing / tool-use environment. Existing gating methods (SRT- or GraphSkillAA-style) would serve as **baselines, not contributions**.

**Risk:** about 15 overlapping preprints appeared between May and December 2026, so this gap could close quickly.

## 4. Comparison strategies (as proposed; mapped to prior work)

| Strategy | Prior instance (baseline) |
|---|---|
| Frozen skill library | SkillsBench curated skills; our L0 / best Paper 1 library |
| Memory-only adaptation | ContinualSkillBench "context + feedback"; Evo-Memory ExpRAG / ReMem; raw-trajectory replay (SkillEvolBench) |
| Independent skill refinement | A Single Rewrite / DRAFT per tool |
| Periodic library optimization | Paper 1 joint library optimizer run every N steps |
| Continual optimization with experience replay | ACE online; replay acceptance (LifecycleSkillBench) |
| Interference-aware optimization | Skill++ differentiation; SkillClash merge; our exposed-item gate |
| Adaptive modification with validation and rollback | SRT, GraphSkillAA, Skill-V, PID-gated |
| (secondary) Parametric update when skill limits are hit | Paper 1 SFT / GRPO recipes |

## 5. Environments and datasets (verified at paper + repository level; not downloaded)

| Environment | Licence (code / data) | Executable tools | Temporal evolution | Feedback | Fit |
|---|---|---|---|---|---|
| **BFCL v3 / v4** (ICML 2025) | Apache-2.0 / Apache-2.0 | simulated stateful Python APIs (multi-turn); web search needs paid SerpAPI | none natural; `multi_turn_miss_func` adds a tool mid-conversation; plain Python, so a drift generator is easy | deterministic AST + state checks | **1st**: deterministic, cheap, continuous with Paper 1 |
| **AppWorld** (ACL 2024) | Apache-2.0, API bundles encrypted; derivatives must stay encrypted | 9 apps, 457 APIs, local | none | state-based unit tests | **2nd**: best multi-step workflows; drift requires editing protected code |
| **τ²-bench** | MIT | simulated DBs plus policy documents | policy / tool edits can be scripted | DB-state checks; **LLM user simulator** (noise, cost) | **3rd**: knowledge / policy evolution |
| MCPEvol-Bench (2607.14642) | no code licence detected; snapshots Apache-2.0 | 123 local MCP servers | 11 mutation operators, 3 snapshots (synthetic, informed by real histories) | **LLM judge** | external realism check only |
| ToolEVO / ToolQA-D (ICLR 2025) | no code licence detected (ToolQA Apache-2.0) | 12 tools, local | 3 synthetic API versions | answer-based | clean controlled drift; licence blocker |
| LifelongAgentBench (2505.11942) | no licence | DB / OS Docker | task sequence only | execution | licence blocker |
| StreamBench (NeurIPS 2024 D&B) | Apache-2.0 | mostly single-step | stream only | reference-based | memory baseline |
| ToolSandbox (2408.04682) | Apple sample-code licence (not OSI) | stateful tools; RapidAPI for search | built-in perturbations | milestones | licence + simulator |
| StableToolBench (+ MirrorAPI) | Apache-2.0 / MIT | cached RapidAPI + simulator | ToolEnv2404 re-crawl vs 2023: possibly *natural* drift (size of the difference unverified) | **GPT-4 judge** | weak for regressions |
| MCP-Bench / MCP-Universe / LiveMCPBench / MCP-Atlas | mostly Apache-2.0 / MIT / CC BY 4.0 | live servers | uncontrolled (the world changes) | LLM judges (MCP-Atlas' judge itself changed in April 2026) | not for regression measurement |

**Answers to the brief:**
- **Executable tools:** BFCL, AppWorld, τ²-bench, ToolQA-D, LifelongAgentBench.
- **Temporal evolution:** **no environment with a reliable success signal has natural tool evolution.** Every option needs a documented drift generator. The 11 operators of MCPEvol-Bench give a realism anchor.
- **Reliable feedback:** deterministic in BFCL and AppWorld; DB-state in τ²-bench (with simulator noise); judge-based in MCP and StableToolBench.
- **Model upgrades:** any frozen deterministic environment works. Local Qwen2.5 1.5B → 7B and the SFT checkpoints already exist here, so an upgrade study needs no new training.
- **Licensing:** clean for BFCL (Apache-2.0) and τ²-bench (MIT); restricted for AppWorld (encryption clause); blocked or unclear for ToolEVO, LifelongAgentBench and MCPEvol code.

**Our own data:** the Paper 2 reserved pids (10,327) and the `p2` request region (2,720 eligible requests) remain untouched for Paper 2. They support a routing-only stream (tool addition / removal / description drift, query-distribution shift over xLAM / When2Call), with deterministic labels. They have no workflow execution.

## 6. Recommendation for Paper 2 (not started)

- **Framing:** model-upgrade and tool-drift non-stationarity for a maintained routing-skill library, with request-level regression ledgers and library-level rollback. The comparison strategies of §4 serve as baselines.
- **Environment, staged:**
  1. our routing stream (Paper 2 reserved data; deterministic);
  2. BFCL v3 with a drift generator for executable multi-turn tools;
  3. optional τ²-bench for policy evolution.
- **Prerequisite:** Paper 1's skill pilot result. Without a measurable skill-optimization effect on frozen routers, a continual skill paper has nothing to maintain.
- **Do not claim:** gating, rollback, pruning, interference-aware rewriting or continual skill creation as mechanisms.
- **Re-check before starting:** "Evolve Where It Matters" (2611.25429) and "Learning While Acting" (2606.04815). These surfaced only in search results and are **unverified**.
