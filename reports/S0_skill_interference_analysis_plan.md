# S0 — Skill interference analysis plan (H3)

**Decision:** D-096. Plan only.

## 1. Question

Does improving one tool's skill make routing worse for other tools? Is coordinated optimization of frequently confused tools better than optimizing each tool independently?

**Prior work (see the literature review):** interference among SKILL.md-style skills is documented. The 2026 preprints listed below were verified by the literature agent at the arXiv abstract page, and none has been reproduced by us:
- "More Skills, Worse Agents? Skill Shadowing…" (arXiv 2605.24050): wrong selection dominates as libraries grow.
- "Lost in Implicit Routing" (2610.18522): skill-load recall collapses with 1,000 distractor skills.
- SkillClash (2610.25064): pairwise takeover.
- "The Regression Tax" (2607.22520): per-task regressions.
- **Skill++ (2611.00544):** rewrites each incoming skill's name and description to differ from its nearest predecessor, and calls the effect "routing interference". It is the closest method to coordinated contrastive refinement.

The defensible part of H3 is therefore **measurement in a controlled tool-routing benchmark with request-level regression ledgers, across model types and against post-training**, not the existence of interference.

## 2. Definitions

**Change model:** a library L changes into L′ by editing a set of tools T_e.

**Item partitions on the evaluation set:**

| Partition | Definition |
|---|---|
| **Direct** | the gold tool ∈ T_e |
| **Exposed** | the gold ∉ T_e but some candidate ∈ T_e (an edited tool is a distractor) |
| **Untouched** | no candidate ∈ T_e (the prompt text is identical; only nondeterminism can change the output) |

NO_CALL items are exposed if any of their candidates was edited.

**Per-item transitions** (L → L′): correct → correct, correct → wrong (**regression**), wrong → correct (**repair**), wrong → wrong (same or different error).

**Interference metrics:**
- **Regression rate on exposed items:** P(correct → wrong | exposed). This is the main interference measure.
- **Net exposed effect:** Δaccuracy on exposed items.
- **Attraction:** on exposed items, the share of new errors whose prediction is an edited tool. An edited tool becomes a magnet when this is high.
- **NO_CALL leakage:** the share of NO_CALL items that become calls to an edited tool.
- **Untouched drift:** Δ on untouched items. It should be 0 under greedy decoding with identical prompts. Any nonzero value measures serving nondeterminism and serves as the noise floor.

**Pairwise interference matrix:** M[i, j] = regression rate on items with gold j when only tool i was edited (single-edit ablation). Measuring it for the top confusion clusters is affordable (§5).

## 3. Arms

| Arm | Edits | Acceptance rule (dev only) |
|---|---|---|
| **I-ind** independent | each tool is refined from its own errors only (gold = tool, or predicted = tool) | accept if accuracy on the tool's **direct** dev items improves; regressions elsewhere are **not** checked (the naive baseline) |
| **I-ind+gate** | as I-ind | accept only if direct accuracy improves **and** exposed-item regressions on dev stay ≤ a registered budget (e.g., net exposed Δ ≥ 0) |
| **I-coord** coordinated | tools are grouped into confusion clusters (dev confusion graph + bge-m3 cosine ≥ 0.70); edits are proposed jointly for a cluster, contrasting its members (S2 "distinguish from") | accept a cluster edit if the **cluster-level** dev accuracy (direct + exposed) improves and the library-level dev accuracy does not drop |
| **I-lib** joint library | one optimizer pass over all clusters with a library-level objective | the library-level dev objective only |
| **I-shuffle** (control) | as I-coord, but each cluster's errors are replaced by another cluster's errors | as I-coord. This tests whether targeting errors matters, or whether any additional rewriting helps |

**Budget control:** all arms share the same number of optimizer calls, candidate evaluations and maximum skill length (see the controlled design).

**Rollback:**
- Every accepted edit is a versioned commit in a modification log: tool, before/after text, cluster, dev metrics, the reason for acceptance.
- A later regression check can roll an edit back.
- The log is an output artefact. Its format must contain only tool text and ids, never request text.

## 4. Analyses

1. On UTRB-v1 and later confirm3, compare the arms' **regression rate on exposed items** and their **net accuracy**, using request-clustered paired bootstrap for paired differences.
2. **Regression ledger:** a list of item ids that regress from S0 to each library (ids only), per model.
3. **Cross-model interference:** does an edit accepted for model A cause exposed regressions on model B? This links to H2 / H5.
4. **Interference by distractor density:** use the density70 count from D-093. Near-duplicate clusters are where coordinated refinement should matter most.
5. **SFT interaction:** SFT models were trained on short R_name descriptions, so longer S2 text may cause more exposed regressions for them. This is part of H4.

## 5. Cost of the pairwise matrix

- The top 20 confusion clusters on dev hold about 60 tools.
- Single-edit ablation means 60 library variants. Each is evaluated only on items containing the edited tool, about 50–150 dev items each, for about 6k item evaluations in total.
- For the 1.5B in a window, that is about 3 minutes at the D-095 throughput of 40 requests/s.
- For Kimi, about $45 at the proxy price, so it is **not** in the minimum pilot.

## 6. What would count as a negative result

- **I-coord shows no improvement over I-ind+gate.** A simple regression gate would then be enough, and coordinated refinement would not be a contribution.
- **I-shuffle performs like I-coord.** The gains would come from rewriting in general, not from targeting errors.

Both outcomes are reportable.
