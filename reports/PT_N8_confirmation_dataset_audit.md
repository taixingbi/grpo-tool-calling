# Paper 1 — N8-A: fresh confirmation dataset (N2-confirm2): construction and audit

**Decision:** D-090.

**Status:**
- **Built and audited;** the audit passes.
- **Not evaluated:** no model has seen it; it is sealed by convention, and `pt_eval.py` refuses `data/processed/pt/n8/` without `PT_N8_CONFIRM_APPROVED=1`.
- **Data handling:** the data are gitignored. Only the code, the manifest and aggregate audit and power results are committed.

**Files:**

| File | Role |
|---|---|
| `paper1-post-training/data/pt_n8_build.py` | builder |
| `pt_n8_audit.py` | independent re-check |
| `pt_n8_power.py` | power |
| `data/manifests/derived/pt_n8.json` | manifest; file sha256 `19cc3364…76f3` |
| `results/PT_N8_audit.json` | audit results |
| `results/PT_N8_power.json` | power results |

## 1. Result

| Track | Requests | Items (× 5 K) | Ambiguity-flagged |
|---|---:|---:|---:|
| Seen tool | 138 | 690 | 8.0% |
| Unseen tool | 159 | 795 | 9.4% |
| Unseen family (neighbourhood) | 8 | 40 | 12.5% |
| NO_CALL (genuine dataset no-call rows) | 305 | 1,525 | 4.7% |
| **Total** | **610** | **3,050** | 6.8% |

**Composition:**
- **Balance:** tool : NO_CALL = 1 : 1 at every K = 5, 10, 20, 50, 100.
- **Fine-grained subset:** 25.6% of tool items have a distractor with cosine ≥ 0.75 to the gold.

**Sources and licences:**

| Source | Requests | Licence |
|---|---:|---|
| xLAM-60k | 305 | CC BY 4.0 |
| xlam-irrelevance | 165 | CC BY 4.0 |
| When2Call train | 138 | CC BY 4.0 |
| glaive-function-calling-v2 | 2 | Apache 2.0 |

Licences are recorded per item; see THIRD_PARTY_NOTICES.md.

**Target missed:** the target of **1,000–1,500 requests was not reached** (§4). The holdout requirements were **not** weakened.

## 2. Construction rules (stricter than N2)

**Independence from every earlier request (67,430):**
- **Compared against:** Paper 1 bench, bench_e, PT splits, every N2 file and every Baseline file.
- **Checks:**
  - source row (pid);
  - exact and normalised text;
  - template skeleton;
  - word-trigram near duplicate, Jaccard ≥ 0.5 (N2 used 0.6);
  - TF-IDF cosine ≥ 0.80.
- **Why TF-IDF:** a lexical-semantic proxy, because request embeddings need the GPU node.
- **Within the set:** the same checks.
- **Excluded:** Paper 2 reserved pids.

**Tool tracks** (trained = any candidate name in PT train_sft / train_grpo or N2 train / control / GRPO pool):
- **Unseen tool:** never trained, and not a functional alias of a trained tool (bge-m3 cosine < 0.88 to every trained tool; 566 registry tools excluded as aliases).
- **Unseen family:** unseen, **and** none of the gold's 5 nearest registry tools is trained.
  - **Why a neighbourhood hold-out:** a cluster-level hold-out is **impossible**. Every one of 40 k-means families (seed 88001) contains ≥ 49% trained names, because training covered the whole registry.
  - **Difference from N2:** N2's held-out families were unseen only for N2-trained arms.
- **Diversity:** at most 2 requests per gold tool.

**Genuine NO_CALL:**
- **Source:** only the source datasets' own no-call or irrelevance rows (no constructed gold-removed items).
- **Candidates:** the row's own offered tools (unsuitable per the source), their semantic neighbours, and random tools.
- **No request-BM25 tools:** the first build showed these are the likeliest to actually fulfil the request; 92% of items tripped the ambiguity heuristic.

**Distractors for tool items:**
- **Mix:** the N2 rule: semantic 40%, lexical 20%, random.
- **Validity:** the gold-equivalence filter (name-equal, description Jaccard ≥ 0.25, name Jaccard ≥ 0.34, cosine ≥ 0.88 excluded).
- **Baseline-shown tools:** never used as distractors.

**Flags** (never relabelled; no human annotation):
- **Tool items:** a distractor at cosine 0.80–0.88 to the gold.
- **NO_CALL items:** a registry-added candidate with request-token Jaccard ≥ 0.30, or whose ≥ 2 name tokens all occur in the request.

## 3. Audit (`pt_n8_audit.py`, re-derived from raw files; passes)

| Check | Result |
|---|---|
| Overlap with earlier requests: pid / exact / normalised / template / trigram ≥ 0.5 / TF-IDF ≥ 0.80 | **0 / 0 / 0 / 0 / 0 / 0** (maxima: trigram Jaccard 0.486, TF-IDF 0.797) |
| Within-set duplicates (template, normalised, TF-IDF ≥ 0.80 pairs) | 0 / 0 / 0 |
| Unseen golds in training; unseen golds that are functional aliases; unseen-family golds with a trained neighbour | 0 / 0 / 0 |
| Duplicate candidate names; Baseline-shown distractors | 0 / 0 |
| Tool items with ≠ 1 gold or gold not a candidate; NO_CALL gold ≠ [NO_CALL]; K mismatch | 0 / 0 / 0 |
| Requests missing a K or with inconsistent labels | 0 / 0 |
| Label balance per K | 305 / 305 at every K |
| Gold-position quartiles vs exact slot shares (χ², df 3; fail if > 16.3) | K5 5.5, K10 2.5, K20 2.3, K50 3.2, K100 1.9 |
| Provenance (source, source_id, licence) present; licence allowed | 100% / 100% |

**Audit fixes made before the data were used** (no model output was involved):
1. The position test first assumed equal quartile sizes, which is wrong at small K (10 positions fall 3 / 2 / 2 / 3). It now uses exact slot shares.
2. "Baseline-shown candidates" first counted golds. Every gold, seen or unseen, appears in some earlier Baseline evaluation candidate list. That exposure is inference-only (frozen Baseline models), and the requests themselves are disjoint. The audit now requires Baseline-shown tools to be absent from **distractors** and reports gold exposure.

**Disclosure:** unlike N2's unseen-tool golds, N2-confirm2's unseen golds were shown in earlier Baseline evaluations. None was ever in a training candidate list of the studied models.

## 4. Why the set is smaller than targeted (blocker; documented, not worked around)

| Constraint | Evidence | What would lift it (needs approval) |
|---|---|---|
| **Genuine NO_CALL rows** are binding for a 1 : 1 balanced design | only 305 independent dataset no-call rows survive the overlap filters | a new public no-call source, or lowering the balance to 1 : 2 (changes the design) |
| Unseen tools: few distinct tools | 972 open-region rows with unseen golds, concentrated on few tools; cap 2 / tool → 159 requests | raise the cap (fewer independent tools), or use the Paper 2 reserved region (4,130 unseen-gold rows; it would consume Paper 2's holdout) |
| Unseen family (neighbourhood) | 228 qualifying tools; only 118 open rows (8 requests at cap 2) | as above; a cluster-level definition is impossible (§2) |

The unseen-family track (8 requests) is **descriptive only**.

## 5. Statistical power (request = sampling unit)

**Method:**
- **Variances:** request-level SDs of paired differences, estimated from the stored (already inspected) N2 eval outputs; no confirm2 outputs were used.
- **Design:** 305 tool + 305 NO_CALL requests, weighted ½ / ½.
- **Test:** α = 0.05 two-sided, power 0.8.

| Paired comparison (proxy) | Request SD tool / NO_CALL | MDE, balanced joint | MDE, tool items | Requests for a 2 pp MDE |
|---|---|---:|---:|---:|
| S-HN − S-conv (different SFT recipes) | 0.255 / 0.332 | 3.4 pp | 4.1 pp | 1,719 |
| S-HN − S-ctrl | 0.244 / 0.332 | 3.3 pp | 3.9 pp | 1,667 |
| S-conv − S-ctrl | 0.165 / 0.182 | 2.0 pp | 2.7 pp | 591 |
| G-uni − start (closely related models) | 0.099 / 0.135 | 1.3 pp | 1.6 pp | 276 |

**Implications:**
- **Close variants:** 610 requests suffice to confirm 2 pp effects between closely related systems, such as a decoupled router vs its own components, or a method vs its calibrated start.
- **Different recipes:** they do not suffice for 2 pp between very different recipes (about 1,700 requests would be needed).
- **Correlation:** requests sharing a gold tool are correlated (≤ 2 per tool). Analyses should cluster by request and report tool-clustered CIs as a sensitivity check.

## 6. Use rules

- **Single use:** evaluated once per registered method cycle, after a freeze of metrics, thresholds (dev-fitted on N2 dev), analysis code and criteria.
- **Never used for selection or tuning.**
- **Not evaluated in D-090.**
