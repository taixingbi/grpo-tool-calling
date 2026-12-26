# S0 — Dataset and contamination plan for skill optimization

**Decision:** D-096. CPU only. The audit below reads data and writes counts; it evaluates nothing.

**Audit:** `paper1-post-training/skills/s0_pool_audit.py` → `results/S0_pool_audit.json` (counts only, no request text).

## 1. Roles of the existing benchmarks (unchanged)

| Set | Role for skill work | Allowed use |
|---|---|---|
| PT training split (`pt/train_sft.jsonl`, 8,000 rows, 1,369 gold tools) and N2 training splits (`n2/train_hn`, `train_ctrl`) | **optimization feedback** (errors, confusion matrix) | read predictions on them; derive edits. These are the rows SFT was trained on, so skill optimization and SFT see the **same supervision** |
| N2 dev (`n2/dev.jsonl`, 960 items = 192 requests × K 5 / 20 / 100) | **accept / reject** of candidate edits; stopping rule | already used for threshold fitting (D-094); dev use only |
| UTRB-v1 (568 requests × 5 K = 2,840 items) | **fixed development-era benchmark**: reported for every arm | evaluation only: never an acceptance signal or a stopping rule, and no UTRB error is shown to an optimizer |
| confirm2 (610 requests, 3,050 items) | **frozen historical confirmation (D-095)** | **not used** for skill optimization or selection. Not described as an untouched test for skill methods. A post-hoc skill evaluation on it would be labelled "historical set, already evaluated" |
| N9 train / dev / diag | paused (D-092) | not used |
| Paper 2 reserved pids (10,327) and the `p2` request region | Paper 2 | not used |

**Why confirm2 is excluded:**
- Its genuine NO_CALL composition drove the D-095 reversal (C2).
- Choosing a skill method that performs well on it would be selection on a seen test.
- Its aggregate results are already public in this repository.

## 2. Is there data for a new independent confirmation set ("confirm3")?

The pool is `data/processed/paper1/pool.jsonl` (88,732 rows). Of these, 53,000 are routing-eligible (`single_tool` or `no_call`).

A request counts as independent only if:
- it is not, by pid, in **any** processed file: Baseline bench / bench_e, every PT / N2 / N8 / N9 split, confirm2;
- it is not reserved for Paper 2;
- its text is not an exact normalised match, template match, trigram-Jaccard ≥ 0.5 near-duplicate or TF-IDF ≥ 0.80 match of any of those requests (`utrb_common.TextIndex`), and not a template duplicate of another accepted request.

| Request region (template hash) | Eligible | Used by pid | Paper 2 reserved | Text-overlap rejects | **Independent** | of which tool | of which genuine NO_CALL | Distinct gold tools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval` | 12,590 | 7,632 | 1,064 | 3,135 | **759** | 704 | 55 | 457 |
| `train` | 37,687 | 22,212 | 4,238 | 8,789 | **2,448** | 2,183 | 265 | 958 |
| `p2` (Paper 2) | 2,720 | — | — | — | not used | | | |

The genuine NO_CALL rows come from bfcl_live_irrelevance (217) and when2call_test gold-removed rows (85). The remainder are project environment no-tool rows.

**Findings:**

1. **Tool requests are sufficient.** 704 independent tool requests remain in the evaluation region. **598 of them (85%)** have a gold tool that is also a gold in the PT training split. A library-level skill edit learned from training-split feedback can therefore be tested on new requests to the same tools. The other 106 give an out-of-library check.
2. **Genuine NO_CALL is the blocker.** confirm2 consumed the genuine no-call rows: only **55** remain in the evaluation region. A confirm2-style 1:1 tool : NO_CALL set from the evaluation region alone would have only **110 requests**.
   - **Proposed resolution:** reserve **all 320 independent genuine NO_CALL requests** for confirm3 (55 eval-region + 265 train-region). These are unused anywhere in the project; the region is only a template hash. Exclude them from every feedback set.
   - That allows **320 tool + 320 NO_CALL = 640 requests**, close to confirm2's 609 eligible. Each request appears at K = 5 / 10 / 20 / 50 / 100, so the set has 3,200 items.
   - The remaining 384 tool requests stay as an unbalanced tool-only supplement, reported separately.
3. **Earlier-project exposure (disclosed):** 667 of the 704 eval-region tool requests are xLAM-60k rows used in the **archived Phase-2 SFT** (`used_in_project_sft`). No model in the Paper 1 / skill matrix was trained on them. Those archived P2-era checkpoints must not be added to a confirm3 evaluation without this caveat.
4. **Public-data exposure (cannot be audited):**
   - xLAM-60k, When2Call and BFCL are public. Qwen2.5 and Kimi K3.1 may have seen them during pretraining.
   - This affects all arms equally, but it limits absolute claims.
5. **Statistical precision:** at 609 requests, confirm2's request-clustered 95% CIs were about ±2.0 pp for contrasts between different models and about ±0.9 pp between closely related arms. A 640-request confirm3 should give similar widths. The minimum detectable effect between two skill libraries on the same model would be about 1–1.5 pp at 80% power. This is an estimate from confirm2 variances, not a simulation.

**If the 1:1 balance cannot be met** (e.g., the semantic-preservation filter removes NO_CALL rows), report the shortfall. Do not substitute constructed gold-removed NO_CALL items without registering them as a separate track: D-095 showed that the NO_CALL construction convention changes conclusions.

## 3. Audit checks to run when confirm3 is built (after approval; CPU)

Against every row of:

| Source | Check |
|---|---|
| Historical training data (PT, N2, N9, Baseline train, the P2-era SFT pools) | pid, exact, template, trigram, TF-IDF |
| Skill-optimization feedback examples (whatever the registered N_fb sample is) | the same checks, plus tool-level (gold of a confirm3 request in the feedback set: expected and reported, not excluded) |
| Development data (N2 dev, PT dev, Baseline dev, N9 dev) | as above |
| UTRB-v1, confirm2, N9 diag | as above (request level) |
| Paper 2 reserved pids and `p2` region | pid and region |
| **Skill texts themselves** (every accepted S1 / S2 card) | 5-gram and entity overlap with confirm3 requests, to detect an optimizer writing evaluation-like phrases into skills even though it never saw confirm3 |

**Build and seal confirm3 before any skill optimization runs:**
- build it, record its sha256 in a manifest, and seal it behind a guard like confirm2's;
- that way no edit can be chosen with knowledge of it.
- **Labels are rule-based**, as in confirm2. There is no human annotation, and the report must say so.

## 4. Feedback and acceptance sets (for the budget controls)

**Problem:** an SFT model's errors on its own training rows are rare and unrepresentative, because it has fitted them. Skill optimization for the **SFT target** therefore cannot mine errors from `pt/train_sft.jsonl`.

**Registered choice:**

| Set | Contents | Used for |
|---|---|---|
| **F (feedback pool)** | the **2,183 unused train-region tool requests** (independent of every processed file; §2) built into K = 5–100 items with the N2 distractor rule on CPU, plus NO_CALL rows from the N2 training splits' existing NO_CALL rows. No model has been trained on F's tool requests | error mining and the confusion matrix, for every target model |
| **A (acceptance dev)** | a disjoint, registered 30% slice of F (by request), never shown to the optimizer | accept / reject of edits |
| **N2 dev** | 192 requests × 5 K | library-level stopping rule and regression check |
| `pt/train_sft.jsonl` | the rows SFT trained on | sensitivity arm for the **base** target only ("same supervision as SFT") |

**N_fb levels:** 250 / 1,000 / about 1,500 requests of F.
- These give a curve, so skill optimization and SFT can be compared at matched label counts. SFT used 8,000 rows.
- The SFT learning curve already exists (P1200 / P2400 subsets, D-078), which gives a supervision-matched reference.

**Excluded from F and A:**
- the 320 genuine NO_CALL requests reserved for confirm3;
- every confirm3 request.

Building F is a CPU step after approval. F's audit uses the same checks as §3.

## 5. What would block the plan

- If confirm3 cannot reach about 600 balanced requests after the semantic and near-duplicate filters, the skill study has **no fresh confirmation**.
- In that case the honest options are:
  - (a) report the skill results on UTRB-v1 as development-era evidence only; or
  - (b) build a new pool from a source not yet downloaded. That needs a licence check and, possibly, a gated-dataset request.
- Neither is done in S0.
