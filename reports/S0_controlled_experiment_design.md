# S0 — Controlled experiment design (Paper 1: skill optimization vs model post-training)

**Decision:** D-096. Design only; **nothing here is approved for execution.** The minimum viable pilot (§7) awaits explicit approval.

**Prior work that constrains the design** (verified at primary pages by the literature review; see [S0_skill_optimization_literature_review.md](S0_skill_optimization_literature_review.md)):
- **Spiegelhalter et al. 2026 (arXiv 2612.05231):** on Qwen3-0.6B–4B, LoRA overtakes in-context learning at about 50 samples, and GEPA "was not competitive" (budgets explicitly unmatched).
- **Small-model function-calling studies (2504.19277, 2612.35696):** they favour SFT.
- **Trace-Free+ (2602.20426):** trained description rewriting is *additive* to agent fine-tuning on Qwen3-4B.
- **BetterTogether and mmGRPO:** prompt and weight optimization together beat either alone, on non-tool tasks.

The prior therefore **does not favour** skill-first optimization for a 1.5B model. The design must make a null or negative result publishable, and it must not assume skill optimization wins.

## 1. Factorial core

| Model (frozen) | Original skills (S0) | Optimized skills |
|---|---|---|
| Qwen2.5-1.5B base | **E0** (exists: UTRB-v1 D-094, confirm2 D-095) | **E1** |
| Qwen2.5-1.5B SFT (`sft_orig`, seed 42; seeds 43 / 44 for the seed check) | **E2** (exists) | **E3** |
| Qwen2.5-7B (shared service) | **E4** (exists) | **E5** |
| Kimi K3.1 (Bedrock) | **E6** (exists) | **E7** |

The E0, E2, E4 and E6 cells already exist on UTRB-v1 under R_name. So only the optimized-skill cells need new inference.

**GRPO checkpoints, included only where they answer a question:**
- `grpo_orig` (GRPO from base): does skill optimization close the same gap as GRPO? GRPO from base is +3.6 joint on UTRB-v1 over base and below SFT.
- `grpo_anc` (anchored GRPO from hard-negative SFT): is a call-threshold model helped or hurt by skills that add "do not use when" exclusions?
- The other variants add nothing new for skills.

**Main contrasts** (registered later, at the pilot freeze; listed here as the design intent):

| Contrast | Question |
|---|---|
| E1 − E0 | H1: does skill optimization improve a frozen small LM? |
| E1 − E2 | H1: how much of the SFT gain does skill optimization recover? Report recovered fraction = (E1 − E0)/(E2 − E0) |
| E3 − E2 | H4: does skill optimization add anything after SFT? |
| (E3 − E2) vs (E1 − E0) | H4: complementarity (interaction) |
| E5 − E4, E7 − E6 | H2: transfer of the base-optimized library, and per-model gains |

## 2. Skill-library arms (baselines and methods)

Every arm produces one library: a text card per in-library tool.

| Arm | Library | Uses feedback? | What it controls for |
|---|---|---|---|
| **L0** | original descriptions (S0) | — | reference |
| **L1-std** | standardized structured card (S2 fields) written **from the description alone**, by the optimizer LM, once per tool | no | format and structure alone |
| **L1-gen** | generic LLM rewrite of the description ("make it clearer"), once per tool | no | rewriting alone |
| **L1-len** | length-matched expansion: S0 text padded to the length of the arm being compared, with non-discriminative paraphrase (registered template) | no | prompt length alone |
| **L1-once** | **one** error-driven rewrite per tool from its false positives / negatives (the "A Single Rewrite Suffices" protocol, 2606.30775) | yes (one pass) | whether iterative / coordinated optimization adds anything over one rewrite |
| **L2-ind** | error-driven **independent** per-tool refinement (S2) | yes | error targeting, per tool |
| **L2-ind+gate** | L2-ind plus a regression gate on exposed items | yes | gating alone |
| **L2-coord** | **contrastive, coordinated** refinement of confusion clusters (S2 "distinguish from") | yes | coordination |
| **L2-shuffle** | L2-coord with feedback taken from the wrong cluster | shuffled | whether error targeting matters |
| **L3-apo** | an established automatic prompt optimizer applied to the library under the same budget | yes | the established method |

**L3-apo candidates:**
- the **per-option optimizer adapters of "Prompt Optimization for Decision Models"** (2612.23206; public code; GEPA / TextGrad / ReAPO over option descriptions): the closest task match;
- **GEPA** (open code, `gepa-ai/gepa`, ICLR 2026);
- a **DRAFT / VGCO-style** tool-documentation editor.

The pilot uses one of these, chosen by code availability and fidelity before the freeze. The others are listed as threats.

**Framing:**
- **L2-coord is not a proposed new method.** Contrastive, coordinated description refinement already exists (Decision Models, JTPRO, Skill++). One production study reports that pair editing adds < 0.5% (A Single Rewrite Suffices).
- L2-coord vs L1-once is therefore a **boundary-condition test** (gap G5): small routers, dense near-duplicate catalogue, NO_CALL.

**Attribution rule:**
- A method gain counts only if it beats **L1-std, L1-gen and L1-len**, and **L2-shuffle**.
- **L2-coord must also beat L2-ind+gate** before coordination is claimed.

## 3. Controls (held equal across feedback arms)

| Factor | Control |
|---|---|
| Optimization data | the same feedback pool F and acceptance slice A ([dataset plan](S0_dataset_and_contamination_plan.md)); the same N_fb per comparison |
| Number of feedback examples | N_fb ∈ {250, 1,000, ≈ 1,500}; compared at equal N_fb. The SFT reference curve (P1200 / P2400 / 8,000) is reported with label counts |
| Optimization iterations | the same number of rounds R and candidates per round |
| Optimizer LM calls / tokens | the same cap on calls and on input + output tokens, logged per arm |
| Optimizer LM | one fixed model for all arms (§6), pinned version string, temperature 0 where supported |
| Description length | per-tool cap (S1 400 / S2 600 characters); total library length reported; L1-len matched to the longest feedback arm |
| Validation budget | the same number of task-model evaluations on A per arm (counted in items) |
| Model checkpoint | sha256 of every local checkpoint verified (as D-095); Kimi model id and date logged |
| Candidate ordering | the fixed candidate order of the benchmark items; the position-robustness check re-runs one arm with reversed candidate order on a 20% subsample |
| Rendering | one renderer (`R_skill`), with the system prompt identical to R_name |
| Prompt sensitivity | each final library is also rendered with 2 registered paraphrased field labels. Reporting the spread follows FormatSpread / POSIX practice |

**Budget accounting is multi-axis.** Every arm reports:
- labelled examples;
- task-model forward passes;
- optimizer tokens;
- GPU-hours;
- dollars.

SFT and GRPO report labelled examples, training GPU-hours and evaluation passes. No single "matched budget" claim is made; the comparison is reported per axis.

## 4. Error-type attribution (which errors need post-training?)

**Each UTRB-v1 item error falls into a D-094 / D-095 failure category:**
- near-duplicate confusion (density70 ≥ 1);
- lexical-ambiguity confusion;
- NO_CALL false call;
- missed call;
- format / parse failure;
- position.

**For each category, report the share of S0 errors:**
- fixed by skills alone (E1 vs E0);
- fixed only by SFT (E2 correct, E1 wrong);
- fixed by both;
- fixed by neither.

This answers "which routing errors require model post-training rather than skill optimization". It also uses the existing forced-choice results to separate discrimination from the call decision, as N7 did.

## 5. Evaluation

**Development-era (all arms):**
- UTRB-v1, joint plus forced choice, on the existing items;
- the R_skill renderer replaces only the candidate text.

**Confirmation (after a later freeze; separate approval):**
- confirm3 (sealed before any optimization);
- the frozen libraries and contrasts, evaluated once.

**Statistics:**
- request-clustered paired bootstrap;
- Holm correction over the registered primary contrasts;
- the per-item regression ledger (S0 → library) for every model.

## 6. Optimizer LM

The optimizer writes and edits skills from error reports. Options:

| Option | Pros | Cons |
|---|---|---|
| **Kimi K3.1 (Bedrock)** | strong; the loop can run during a GPU window (the shared 7B is down then); about $0.04 per call (proxy) | paid; also a target (E7), so "optimized by Kimi for Kimi" is a self-optimization cell (excluded from the pilot) |
| Qwen2.5-7B (shared service) | free; open weights | unavailable during a window, so the loop must be round-based across windows (more downtime); weaker optimizer |
| A different frontier model | separates the optimizer from every target | new approval and integration |

**Recommendation:** Kimi K3.1 as the single optimizer for all arms, with the self-optimization cell excluded. The Bedrock reservation window (2027-01-04 05:00Z – 01-05 06:30Z) must be avoided.

## 7. Minimum viable pilot (screening; for approval)

**Scope:**
- **Targets optimized:** 1.5B base and 1.5B SFT (seed 42).
- **Arms:** L0, L1-std, L1-len, L1-once, L2-ind+gate, L2-coord and L3-apo (one optimizer).
- **Feedback:** N_fb = 1,000.
- **Rounds:** R = 4 rounds of up to 40 cluster edits each.

L1-gen and L2-shuffle are dropped from the screen; they return in the full study only if the screen passes.

**Steps:**

| Step | Where | Work | Estimate |
|---|---|---|---|
| P0 | CPU | build and seal confirm3; build F and A; R_skill renderer, semantic-preservation and leakage checks, the modification log, tests | CPU only |
| P1 | Bedrock | L1-std and L1-len libraries for about 1,400 in-library tools (batched 10 tools per call) | about 140 calls, about $6 |
| P1b | Bedrock, after W1 | L1-once libraries (one rewrite per erring tool, for base and for SFT) | about 2 × 300 calls, about $25 |
| W1 | gpu-node-1 window | S0 predictions of base and SFT on F and A (about 1,000 + 450 requests × 5 K), plus N2 dev | about 15k requests, about 10 min |
| W2 | window plus Bedrock | optimization loops: L2-ind+gate, L2-coord and L3-apo for 2 targets. Candidate edits are evaluated only on affected A items (50–150 each) and gated on N2 dev | 3 arms × 2 targets × 4 rounds × 40 edits × about 100 items ≈ 96k requests plus gates, about 45 min; optimizer about 3 × 2 × 4 × 40 = 960 calls, about $40 |
| W3 | window | UTRB-v1, joint plus forced, for 6 new libraries × {base, SFT} (L0 exists), plus `grpo_orig` and `grpo_anc` with L2-coord | (6 × 2 + 2) × 5,680 ≈ 80k requests, about 35 min |
| S | shared 7B service (8 workers) | E5: 3 libraries (L1-std, L2-coord-base, L2-coord-SFT) × UTRB-v1 joint plus forced | about 17k requests, about 65 min of service time, no downtime |
| K | Bedrock | E7: L1-std and L2-coord-base, UTRB-v1 joint only | 2 × 2,840 items at about 2.5k input tokens per item; about $55–70 (proxy) |

**Totals:**
- **Windows:** 3, about 1.5 h of downtime in all, each under 60 min. W1 and W2 can share one window if W2 fits; otherwise W2 is split.
- **Training:** none; 0 training GPU-hours.
- **Frontier API:** about $125–145 at proxy prices, under a requested cap of **$175**.

**Pilot pass criteria** (registered before W2; screening only, not confirmatory):
1. On UTRB-v1, the best feedback library (L1-once, L2-coord or L3-apo) on base beats L0, L1-std and L1-len by ≥ 2 pp joint (request-clustered CI excluding 0). Otherwise H1 is negative, and the skill-first paper becomes "skills do not substitute for SFT at 1.5B", which is still reportable.
2. L2-coord on SFT ≥ L0 on SFT (no harm), with the regression rate on exposed items reported.
3. Is L2-coord better than L1-once and L3-apo? This is descriptive; either outcome is reported. A null result here replicates "a single rewrite suffices" in a harder setting.
4. Transfer: the sign and size of E5 − E4 and E7 − E6 for the base-optimized library are reported. This is descriptive in the pilot.
