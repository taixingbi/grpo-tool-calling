# S0 — Related-work comparison matrix

**Decision:** D-096.
- **Sources and verification status:** see [S0_skill_optimization_literature_review.md](S0_skill_optimization_literature_review.md).
- **Entries:** the works closest to Paper 1 / Paper 2 come first; foundations follow.
- **"—"** means not reported in what was read.

**Column key:**

| Column | Meaning |
|---|---|
| **Target** | what is optimized: I = instruction, D = tool / skill descriptions, S = skill documents, P = program, W = weights |
| **Weights** | whether the *task model's* weights are updated (an optimizer or rewriter model may be trained: "opt") |
| **Unit** | single item / per-tool / library-level (coordinated) |
| **Xfer** | cross-model transfer evaluated |
| **Cont.** | continual / non-stationary evaluation |
| **FT cmp** | compared against fine-tuning of the task model (matched?) |
| **NO_CALL** | abstention option in routing |
| **Interf.** | measures cross-item interference / regressions |

## A. Closest to Paper 1 (tool / skill routing by descriptions)

| Work | Problem | Target | Method / feedback | Weights | Unit | Xfer | Cont. | FT cmp | NO_CALL | Interf. | Data / code | Main limitation | Overlap with us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Prompt Optimization for Decision Models (2612.23206) | option selection via descriptions | D (per option) | 6 optimizers; contrastive chosen-vs-correct feedback; validation revert | no | per option, optimized jointly | 2 other decision models (unnamed) | no | no | — | not measured | MTOP, Banking77, CLINC150, MASSIVE, MetaTool; code public | proprietary decision APIs only; 1 run per optimizer | **very high** (method) |
| A Single Rewrite Suffices (2606.30775) | skill collision in routing | D | FP / FN / TP-driven rewrite; best train F1 | no | per skill (+ dual pair editing) | no | no | no | no | no (regression cases only) | 9 production skills; ToolBench | tiny production set; placeholder ToolBench descriptions | **very high**; pair editing ≈ no gain |
| JTPRO (2604.19821) | tool-agent instructions + schemas | I + D | reflective; minibatch and validation acceptance | no | local + global | no | no | no | yes ("none") | no | ToolACE, in-house ETID | private data | high |
| VGCO (2512.13860) | many overlapping tools | D + retrieval context | failure-triggered hierarchical editors; verified acceptance | editor optional | per tool | per-model runs (not transfer) | no | no | — | no | xLAM top-100, BFCL | no transfer, no small LMs | high (xLAM-based, like ours) |
| Trace-Free+ (2602.20426) | descriptions for unseen tools | D | trained rewriter (curriculum) | opt (rewriter) | per tool | yes (GPT-4.1, Claude, Gemini, Qwen3-4B) | no | additive to agent FT (not matched) | — | no | StableToolBench, RestBench, BFCLv2 | one rewriter base | high (skill + FT) |
| DRAFT (2410.08197) | learning tool docs | D | explore → learn → rewrite | no | per tool | **yes** (GPT-4o → GPT-4o-mini, Llama-3-70B) | no | no | — | no | ToolBench I3, RestBench; code | large models only | medium-high |
| DOCSCHISEL (2608.10037) | documentation fields | D (fields) | trace-driven add / remove / refine | no | per tool | backbone study (field effects flip) | no | no | — | no | WorkBench, API-Bank | no direct transfer test | medium (backbone dependence) |
| Skill++ (2611.00544) | routing interference as the library grows | D (name + description) | differentiate from the nearest predecessor | no | incoming skill vs predecessors | 5 routers | **yes** (sessions) | no | — | yes (selection) | 731 skills | — | high (coordinated) |
| PA-Tool (2510.07248) | small-LM schema misalignment | tool names | peakedness-guided renaming | no | per tool | per model by design | no | **argues against FT** (no controlled cmp) | — | no | MetaTool, RoTBench | names only | medium (skill-first for small LMs) |
| MCP smells (2602.14878; 2602.18914) | description quality | D | rubric augmentation / mutation | no | per tool | 3 agents | no | no | — | **16.67% regressions** | 856 MCP tools; 10,831 servers | rubric-based | medium (S2 fields) |
| AvaTaR (2406.11200) | tool-use prompts | I | contrastive comparator (pos / neg) | no | single | — | no | no | — | no | STaRK etc.; code | not routing | medium |

## B. Prompt / skill optimization versus or with fine-tuning

| Work | Models | Tasks | Finding | Budget matched? | Overlap |
|---|---|---|---|---|---|
| Spiegelhalter et al. (2612.05231) | Qwen3 0.6–4B | 17 incl. 4 function-calling | LoRA > ICL from about 50 labels; GEPA not competitive | no (labels only) | **high** (small Qwen; prior against skill-first) |
| GEPA (2507.19457) | Qwen3-8B, GPT-4.1-mini | QA, IF, math, privacy | beats GRPO on average; loses on AIME; small → large transfer | no | high (baseline) |
| BetterTogether (2407.10930) | 7–8B | QA, math, Iris | PO + FT best | no | high (H4 design) |
| mmGRPO (2508.04660) | — | programs | PO + GRPO best | — | medium |
| NPO (2608.27266) | — | IFBench, HotpotQA | simple revision ≈ GEPA; GRPO wins on some | — | medium |
| Trace-Free+ | Qwen3-4B base / FT | tool use | additive | no | high |
| Tools Inside-Out (2612.35696) | Llama-3.2-3B | BFCL | SFT ≫ DPO / GRPO; look-alike → no-call data | — | parallels our D-076–D-095 |

## C. Cross-model transfer and upgrades

| Work | Transfer studied | Result | Granularity |
|---|---|---|---|
| PromptBridge (2512.01420) | GPT-4o / o3 / o4-mini / Llama / Qwen3 / Gemma | strong drift; a learned mapping recovers most | whole prompt |
| Hierarchical translation (ICLR 2026 workshop) | across families | semantic part transfers; format / schema needs adapting | 2 layers |
| MetaSPO (2505.09666) | Llama-3.2-3B → 8B / Qwen2.5-7B / GPT-4o-mini | positive; about 5-pt gap on Qwen2.5-7B | system prompt |
| Mind Your Format; FormatSpread; POSIX | many | weak / negative transfer of formats | template |
| Chess PO benchmark (2610.00416) | 8 targets | pair-dependent (31+ / 16−) | prompt |
| Skill Transfer (2611.18624) | strong → weak agents | localized repair of a skill | sub-skill (graph diff) |
| MUSCLE (2407.09435) | Llama 1 → 2 adapters | negative flips; reduced up to 40% | instance level (parametric) |
| Item-level API-migration regressions (2608.17719) | GPT-5.4 → 5.6 | up to 8.3% items regress | instance level |
| AFTER (2606.23127) | cross-model skills | multi-model sources best; some skills lose value | per skill |

**Gap in this table:** no row transfers *tool-routing* skills from a ~1.5B source to its own SFT checkpoint, a larger sibling and a frontier API with per-tool decomposition.

## D. Continual skill libraries (Paper 2)

| Work | Change type | Library ops | Validation / rollback | Model upgrade as a shift? |
|---|---|---|---|---|
| ExpeL | task stream | add / edit / vote / delete | — | no |
| ACE (2510.04618) | task stream | incremental deltas | — | no |
| Skill++ | sessions (library growth) | rewrite new skills | — | no |
| EFRE (2610.11373) | task stream | repertoire: refine or spawn | — | no |
| SkillGuard (2605.10990) | skill drift | detect + repair | contract checks | no |
| SRT (2611.36802) | edits | commit / repair / rollback | **per-skill regression suite** | no |
| GraphSkillAA (2609.20455) | edits | attribution-guided | local + global gates, rollback | no |
| Skill-V (2610.11781) | edits | versioned contracts | non-regression replay | no |
| VaG (2608.05810) | self-evolution | pre-commit gating | gate | 4 backbones (static transfer) |
| PID-gated (2610.16129) | drifting tasks, noisy feedback | gated edits | rollback | no |
| LifecycleSkillBench (2611.39662) | facts, interfaces, policies | localized patches | replay acceptance | **no (explicitly not)** |
| EvoHarnessBench (2609.04280) | harness (tools / skills / agents) | — | retention | no |
| MCPEvol-Bench (2607.14642) | MCP server mutations (11 operators) | — | — | 12 models evaluated, no upgrade stream |
| ContinualSkillBench (2608.03874) | task stream | — | — | no; **no-library ≈ library** |

**Gap in this table:** a model upgrade as a non-stationarity event for a maintained library, with request-level regression ledgers, in a deterministic tool-routing setting.

## E. Foundations (established; cited, not competitors)

| Line | Works |
|---|---|
| APO / textual gradients / evolutionary | APE, GrIPS, ProTeGi, OPRO, EvoPrompt, Promptbreeder, PromptAgent, TextGrad, Trace, DSPy / MIPROv2 / SIMBA, GEPA |
| RL for prompts | RLPrompt, TEMPERA, PRewrite, BPO, MAPO, TAPR, CAPO / DCAPO |
| Skill libraries | Voyager, Reflexion, ExpeL, AWM, ASI, SkillWeaver, Dynamic Cheatsheet, ACE, Anthropic Agent Skills, SkillsBench |
| Tool retrieval / routing | Gorilla, ToolLLM, COLT, Re-Invoke, ToolGen, Toolshed, ToolRet, RAG-MCP, ScaleMCP, MCP-Zero, ToolScope, SkillRouter |
| Call / no-call | When2Call, To Call or Not to Call, DiaFORGE |
| Drift | Chen–Zaharia–Zou, regression testing for evolving APIs, MUSCLE, Aging of Prompt Engineering |
