# S0 — Cross-model skill transfer design (H2, H5)

**Decision:** D-096. Design only. The full matrix is **not** approved; the screening subset (§4) is part of the minimum pilot awaiting approval.

## 1. Questions

1. **Within-model gains:** for each target model, how much does a library optimized *for that model* help?
2. **Transfer:** how much of that gain does a library optimized for another model keep, and is any transfer negative?
3. **Model-specific vs model-agnostic:** does a library optimized for several models at once (or with no model feedback) transfer better than one optimized for a single model?
4. **Model change:** after switching models, which skills should be re-optimized, all of them or a subset? What does each option cost? (H5; gap G3)

**Priors from the literature** (see the review):
- Small → large transfer is often positive: GEPA (Qwen3-8B → GPT-4.1-mini), MetaSPO (3B → Qwen2.5-7B, about 5 points short of target-optimized).
- Transfer is pair-dependent: the chess PO benchmark found 16 of 49 pairs negative.
- Format / field effects can flip across backbones: DOCSCHISEL, Mind Your Format.
- Semantic directives transfer better than format: the ICLR 2026 workshop paper on prompt translation.

## 2. Full matrix (proposed; not approved)

Rows are the libraries; columns are the evaluation models; every cell is an evaluation on UTRB-v1 (joint plus forced).

| Library ↓ / evaluated on → | Qwen 1.5B base | Qwen 1.5B SFT | Qwen 7B | Kimi K3.1 |
|---|---|---|---|---|
| L0 original (S0) | exists | exists | exists | exists |
| L1-std structured, no feedback | eval | eval | eval | eval |
| O_base: optimized for Qwen base | **diagonal** | eval | eval | eval |
| O_sft: optimized for Qwen SFT | eval | **diagonal** | eval | eval |
| O_7b: optimized for Qwen 7B | eval | eval | **diagonal** | eval |
| O_kimi: optimized for Kimi | eval | eval | eval | **diagonal** (optimizer = target: self-optimization) |
| O_agn: model-agnostic (accept only edits that help on ≥ 2 of {base, SFT, 7B} on the acceptance set) | eval | eval | eval | eval |

**Derived quantities per cell (target t, library L):**
- **Gain:** g(L, t) = acc(L, t) − acc(L0, t).
- **Transfer ratio:** g(O_s, t) / g(O_t, t), the share of the on-target gain recovered by a library from source s.
- **Negative transfer:** g(O_s, t) < 0, with its CI.
- **Per-tool transfer:** for each edited tool, Δ on its direct items in t vs in s, giving keep / lose / reverse counts.
- **Regression ledger:** items correct under L0 but wrong under L, per target, compared across targets (MUSCLE-style negative flips).

## 3. Model-change experiment (H5)

**Scenario:** a deployed library O_s, a new model t.

| Policy | Cost | Description |
|---|---|---|
| **keep** | 0 | use O_s unchanged on t |
| **revert** | 0 | fall back to L0 |
| **full** | full optimization budget on t | re-optimize every skill for t (equals O_t) |
| **subset-gain** | a fraction of the budget | re-optimize only the skills whose gain on s was in the top q% |
| **subset-regress** | fraction | re-optimize only the skills whose direct items regress on t when O_s is applied: one evaluation pass to detect, then optimize those |
| **subset-random** | the same fraction | a control |

**Outcome:** the accuracy-cost frontier (optimizer calls, task-model evaluations, dollars) on t. A subset policy is useful only if it is on the frontier, above subset-random.

**Model pairs:**
- base → SFT (same weights family, post-training change);
- 1.5B → 7B (scale);
- 7B → Kimi (family);
- the reverse direction for at least one pair.

Base → SFT is the most production-relevant: it mirrors "the model was fine-tuned under us".

## 4. Screening subset (part of the minimum pilot)

The minimum pilot builds **O_base** and **O_sft** only. Its transfer screen is 7 new cells:

| Library | base | SFT | 7B | Kimi |
|---|---|---|---|---|
| L1-std | ✓ | ✓ | ✓ | ✓ |
| O_base | ✓ (diag) | ✓ | ✓ | ✓ |
| O_sft | ✓ | ✓ (diag) | ✓ | — |

Notes:
- The **Kimi** cells use joint routing only; local and 7B cells use joint plus forced.
- **O_7b, O_kimi and O_agn** are deferred until the screen shows a nonzero on-target gain.
  - O_7b's loop would run on the shared service for hours.
  - O_kimi's loop would cost about $300–500 at proxy prices, mostly in validation calls.
- **H5 policies** in the screen: **keep / revert / subset-regress** for base → SFT only.
  - subset-regress costs one extra pass over the acceptance set plus a partial loop.

## 5. Controls specific to transfer

- **Identical rendering** (R_skill) and identical items for every model.
- **Pinned models:** for Kimi, the model id and a date stamp. The vendor may change it between cells (Chen et al.), so all Kimi cells of the screen run in one batch.
- **Length:** every library is length-reported. L1-len is the length control on the base and SFT columns.
- **Prompt sensitivity:** two field-label paraphrases on the diagonal cells give the spread. Off-diagonal effects smaller than the diagonal spread are not interpreted.
- **The SFT checkpoint was trained on R_name** with short descriptions, so S2 / R_skill is out of distribution for it. The L1-std column on SFT separates "format shift" from "optimized content".

## 6. Cost of the screen (estimates; proxy prices; not approved)

| Cells | Requests | Where | Estimate |
|---|---|---|---|
| base / SFT × 3 libraries (diagonal + off-diagonal) | 6 × 5,680 | window W3 (shared with the main pilot) | about 15 min |
| 7B × 3 libraries | 3 × 5,680 | shared service, 8 workers | about 65 min of service time |
| Kimi × 2 libraries (L1-std, O_base), joint | 2 × 2,840 | Bedrock | about $55–70 (input grows from about 1.0k to about 2.5k tokens per item with S2 cards) |
| H5 subset-regress base → SFT | about 7k requests plus a partial loop | window W2 / W3 plus Bedrock optimizer | about 5 min; about $10 |
