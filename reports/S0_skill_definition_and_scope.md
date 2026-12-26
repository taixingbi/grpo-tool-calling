# S0 — What counts as a skill (definition and scope)

**Decision:** D-096 (research preparation only; nothing here was run on a GPU or a paid API).

## 1. Why a definition is needed

Our benchmarks (UTRB-v1, confirm2, the Baseline sets) describe each candidate tool by a **name and a one-line description**. The measured length on the N2 / UTRB-v1 candidates is **12 words on average (median 12, 90th percentile 17)**. The R_name routing prompt truncates each description to **400 characters** (`paper1-tool-routing/routing/conditions.py`, `_routing_user`).

A one-line description is not a complete agent skill in the sense of the 2025–2026 skill literature: instructions, conditions of use and possibly executable steps (see [S0_skill_optimization_literature_review.md](S0_skill_optimization_literature_review.md)). We therefore separate four levels. Each says exactly which text may change.

## 2. Optimization levels

| Level | Name | What may change | What must not change | Where it is used |
|---|---|---|---|---|
| **S0** | Original tool card | nothing (dataset name + description) | — | every completed experiment |
| **S1** | Optimized tool description | the free-text description of a tool (one field) | tool name / identifier, arguments, API semantics, permissions, gold labels | Paper 1 |
| **S2** | Structured routing skill | a structured card per tool, in fixed fields:<ul><li>**purpose** (one sentence);</li><li>**use when** (applicability conditions);</li><li>**do not use when** (exclusions, including "request needs no tool");</li><li>**distinguish from** (how this tool differs from functionally similar tools, phrased by capability, optionally naming the similar tool)</li></ul> | as S1, plus no example requests copied from feedback data (see §4) | Paper 1 |
| **S3** | Executable workflow skill | instructions, tool sequences, operational constraints, checks (SKILL.md-style) | tool implementations, permissions | Paper 2 only, and only if an environment supports executable multi-step workflows |

Notes:
- **S1 vs S2 is a format difference as well as a content difference.** S2 is longer by construction. Every S2 comparison therefore needs a **length-matched control** (see [S0_controlled_experiment_design.md](S0_controlled_experiment_design.md)).
- **System-prompt changes** (e.g., the existing NO_CALL rule `NC_RULE`) are **not skills**. They are a separate, global optimization target ("router instructions"). Mixing them with per-tool skills would confound attribution. Paper 1 keeps the R_name system prompt fixed in every skill arm. A separate, clearly labelled arm may optimize only the global instruction (an APO baseline).
- **Few-shot demonstrations** are also out of scope for S1 / S2. They are supervision inside the prompt and would blur the comparison with SFT. They may appear only as an explicitly labelled baseline (e.g., a DSPy-style demonstration optimizer) with its own budget.

## 3. Rendering

S1 replaces the description string. S2 requires a new prompt condition, **`R_skill`**, rendered as:

```
- <tool name>: <purpose>
  Use when: <...>
  Do not use when: <...>
  Distinguish from: <...>
```

Rendering rules:
- The system prompt and answer format stay identical to R_name.
- The 400-character truncation is replaced by a registered per-tool cap (proposed: 600 characters for S2; S1 keeps 400).
- The renderer is code: it will live in `paper1-post-training/skills/` and be unit-tested before any run.

**Consequence for SFT and GRPO checkpoints:** every Paper 1 checkpoint was trained on R_name with short descriptions. S2 is therefore **out of the training distribution** for SFT models. That is part of H4 (complementarity), not a bug, but it must be reported as such.

## 4. What a skill edit must preserve (semantic-preservation contract)

A candidate edit is admissible only if **all** of these automatic checks pass. No human labels are claimed.

1. **Identity:** name, identifier, argument schema and gold labels are byte-identical. Only the description / S2 fields change.
2. **No request leakage:**
   - no 5-gram from any feedback request appears in the skill;
   - no named entity, number or quoted string from feedback requests appears unless it is already in the original description or the tool name.
   - This blocks the optimizer from memorising requests inside a description.
3. **No label leakage across tools:** a skill may not name a tool's gold requests or claim another tool's capability. Its "distinguish from" field may name another tool only if both tools share a confusion cluster.
4. **Semantic consistency (automated, disclosed as automated):** a frozen judge model, separate from all target models, rates whether the edited skill describes the same capability as the original. It is registered before use. Judge disagreements are logged, not hidden. This is an automated filter, **not human validation**.
5. **Length within the registered cap** (and recorded for the length analysis).

Rejected edits and their reasons are kept in the modification history (see [S0_skill_interference_analysis_plan.md](S0_skill_interference_analysis_plan.md)).

## 5. Unit of optimization

| Unit | Definition | Used for |
|---|---|---|
| Single skill | one tool's S1 / S2 card | independent refinement (H3 baseline) |
| Confusion cluster | tools linked by observed confusions (gold → predicted) or bge-m3 cosine ≥ 0.70 near-duplicates | coordinated / contrastive refinement (H3) |
| Library | all tools that appear as gold in the optimization feedback set | joint library optimization; transfer (H2, H5) |

**Library scope for Paper 1:**
- the 1,369 distinct tools that are golds in the PT training split (`pt/train_sft.jsonl`);
- plus tools appearing as candidates in feedback items.
- Tools outside the library keep S0 text.
- Evaluation reports **in-library** and **out-of-library** items separately.

## 6. Out of scope for Paper 1

- **S3 workflow skills:** single-decision routing has no workflow to execute.
- **Tool implementation changes and argument filling:** the historical execution phases (P3–P4H) are archived.
- **Changes to UTRB-v1, confirm2 or any historical data:** never.
