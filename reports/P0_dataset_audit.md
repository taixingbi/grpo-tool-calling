# P0 — Dataset audit

Date: 2026-12-22 · Commit: see `git log` · Raw numbers: [`results/P0_dataset_audit_stats.json`](../results/P0_dataset_audit_stats.json)
Reproduce: `make dataset-download && make dataset-audit`

**Evidence levels used below**

- **Measured**: computed by `scripts/dataset_audit.py` on the pinned files listed in `data/manifests/`.
- **Metadata**: read from the HF Hub or GitHub API on 2026-12-22. A license here is the *declared* license, not a legal review.
- **Reported**: from the dataset card or paper and **not verified locally**. Treat it as a claim.

## 1. Availability, licenses, revisions

| Dataset | Source / pinned revision | Declared license | Access | Size | Status |
|---|---|---|---|---|---|
| xLAM Function Calling 60K | HF `Salesforce/xlam-function-calling-60k` @ `26d14eb` | CC-BY-4.0 | **Gated (auto-approve)**. Download returns **403**: this HF account has not accepted the terms | 96 MB (1 JSON) | **Blocked; not audited** |
| Glaive Function Calling v2 | HF `glaiveai/glaive-function-calling-v2` @ `e7f4b64` | Apache-2.0 | open | 271 MB | Measured |
| BFCL v4 (single-turn AST) | GitHub `ShishirPatil/gorilla` @ `6ea5797`, `bfcl_eval/data` | Apache-2.0 | open | 7.7 MB used | Measured |
| BFCL v3 | HF `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @ `61fc060` | Apache-2.0 | open | 12 MB | Metadata only. Superseded by v4 in the repo |
| APIGen | Methodology (Liu et al. 2024); xLAM-60k is its released output | n/a | n/a | n/a | Provenance only (see §4) |
| APIGen-MT-5k | HF `Salesforce/APIGen-MT-5k` @ `abc4a51` | **CC-BY-NC-4.0** | open | n/a | Metadata only. Non-commercial: unsuitable for the Enterprise track |
| ToolBench | GitHub `OpenBMB/ToolBench` (Apache-2.0; last push 2025-05); HF mirror `tuandunghcmut/toolbench-v1` (541 MB, unofficial) | Apache-2.0 (code) | open | n/a | Metadata only. Evaluation needs live RapidAPI calls or its cached server, which is not deterministic |
| τ-bench | GitHub `sierra-research/tau-bench` @ `59a200c` (MIT); successor `tau2-bench` @ `9daa383` (MIT, active) | MIT | open | small | Metadata only. Retail and airline domains, 32 tool files, train/dev/test task splits for retail |
| API-Bank | HF `liminghao1630/API-Bank` @ `12e8158` | MIT | open | 113 MB | Metadata only. Level 1–3 train and test files |
| ToolSandbox | `github.com/apple/ToolSandbox`: **API returns Not Found**; `apple/ml-toolsandbox` is also not found | unknown | **unverified** | n/a | **Could not verify availability or license** |
| Companions (no-tool data) | `MadeAgents/xlam-irrelevance-7.5k` (CC-BY-4.0), `nvidia/When2Call` (CC-BY-4.0), `Team-ACE/ToolACE` (Apache-2.0) | as listed | open | n/a | Metadata only. Candidates to fill xLAM's no-tool gap |

## 2. Measured statistics

| | Glaive v2 (first decision per conversation) | BFCL v4 (11 single-turn categories) |
|---|---|---|
| Raw records → canonical samples | 112,960 → 112,955 (5 unparsable calls) | 3,475 → 3,475 (0 errors); `live_relevance` (16) excluded because it has no gold |
| Task types | no_tool 75,193 · single_step 37,762 | single_step 1,911 · parallel 440 · no_tool 1,124 |
| No-tool breakdown | 40,595 tools offered but not needed · 34,598 no tools offered | irrelevance 240 · live_irrelevance 884 |
| Unique tool names / distinct definitions | 1,071 / 27,303 | 1,702 / 3,102 |
| Tools offered per sample (mean / p95 / max) | 0.83 / 2 / **2** | 2.46 / 6 / 37 |
| Calls per sample (mean / max) | 0.33 / 1 (**no parallel calls**) | 0.91 / 8 |
| Args per call (mean / p95 / max) | 1.79 / 3 / 6 | 2.96 / 5 / 16 |
| Calls with nested (object/array) args | 12.5% | 11.9% |
| Calls on tools with enum params | 0.9% | 34.0% |
| Samples whose gold label fails validation | 741 (0.66%) | 90 (2.59%) |
| Exact duplicates (excess copies) | **27,133 (24.0%)** | 3 |
| Near-duplicates (normalized user text, excess) | 68,207 (60.4%) | 299 |
| Template groups / largest group | 43,885 / 3,860 | 2,974 / 194 |
| Qwen2.5 chat-template tokens incl. tools and gold (2k sample: mean / p95 / max) | 215 / 364 / 1,157 | 708 / 1,733 / **6,117** (2.1% > 2,048; 0.15% > 4,096) |

Multi-step: Glaive with all decision points yields 356,797 samples, including 38,211 multi-turn tool calls (a call made after an earlier tool response or user turn) and 83,561 text answers that follow a tool response. These are sequential *conversations*, but there is no executable environment behind them. The tool responses are model-generated text. None of the audited single-turn data supports execution-based task-success metrics.

### Label problems found

- **Glaive.** 351 samples list the same tool twice. 486 calls omit a required argument: 151 at the top level, 335 inside nested objects. 127 calls use arguments not in the schema. 19 tool schemas are invalid JSON Schema (for example `"required": true`). There are 5 unparsable calls. The 24% exact-duplicate rate is mostly repeated canned conversations; it needs deduplication before any use.
- **BFCL gold violates its own tool schemas in 90 samples.** Causes include `'dontcare'` or `'N/A'` given for enum or integer params (inherited from the SGD-derived live data), `False` for string params, missing required params, and `"data['sales']"` given as an expression for an array param. **Consequence for Phase 1:** BFCL must be scored by matching against its acceptable-value lists (`argument_options`), never by "gold is schema-valid". We report BFCL "schema validity" for model outputs separately and note this ceiling.
- Two adapter bugs were found and fixed during the audit, which shows the validator catches real problems. Glaive writes `arguments` either as a quoted string or as a raw object (2.4k false parse errors before the fix). BFCL nests acceptable-value lists inside dict arguments (130 false "invalid" labels before the fix).

### Tool categories

These come from a keyword heuristic over each distinct tool definition (indicative only):

- **Glaive** is consumer-heavy: finance 5.5k, media 5.0k, text utilities 4.6k, math 4.0k. It has only 82 devops/enterprise tools.
- **BFCL** is broader. It has 383 devops/enterprise-like tool definitions, mostly in `live_*`.
- Neither dataset matches the Phase 3 personal and enterprise tool families well, which is why the custom environment is needed.

## 3. Contamination: Glaive vs BFCL v4

| Check (over 3,475 BFCL samples) | Result |
|---|---|
| Exact normalized query match | 0.29% (10 samples) |
| Template match (entities, numbers and quotes masked) | 5.9% |
| Any shared 8-gram | 6.2% |
| BFCL tool names seen in Glaive | 4.1% |
| BFCL tool name+description seen in Glaive | 0.0% |

Contamination is low. Template matches are mostly generic phrasing. Before any Glaive-derived training, the 10 exact matches and the template-matching samples will be removed from training.

**xLAM vs BFCL has not been measured** because the data is blocked. This is the more important check. APIGen draws its APIs from ToolBench/RapidAPI (reported), and BFCL's REST/executable categories also use RapidAPI-style APIs. It must run before xLAM is used.

## 4. Provenance notes

- **APIGen and xLAM-60k are not independent.** APIGen (Liu et al., 2024, arXiv 2406.18518) is the generation pipeline, and xLAM-60k is its released dataset. The following are reported, not verified: 60,000 samples, 3,673 APIs in 21 categories, and query styles simple / multiple / parallel / parallel-multiple. They were checked by format, execution and semantic verifiers, and there are **no irrelevance (no-tool) samples**. APIGen-MT-5k is a later multi-turn sibling under an NC license.
- `MadeAgents/xlam-irrelevance-7.5k` is built from xLAM and is not independent of it.
- BFCL v4 at the pinned commit is newer than the HF v3 mirror. Use the GitHub commit as the version of record.
- ToolBench's HF copy is an unofficial mirror. Prefer the official repo if it is used at all.

## 5. Recommendation

**Primary SFT dataset: xLAM Function Calling 60K, conditional on its audit passing after access is granted.** Reasons:

1. It has the strongest tool-selection signal of the candidates (reported: several candidate tools per sample, parallel calls, 3.6k APIs). Glaive is measured as weak here: at most 2 tools offered, 1.07k tool names, no parallel calls, and 24% exact duplicates.
2. Its labels are execution-verified (reported).
3. Its CC-BY-4.0 license permits research and commercial use with attribution.

Gaps to fill:

- **No-tool data.** Add `xlam-irrelevance-7.5k` (from xLAM) or the deduplicated Glaive `tools_not_needed` subset. Glaive is the more independent choice.
- **Multi-step data.** Comes from the Phase 3 environment.

**Fallback if xLAM fails its audit** (high BFCL contamination or a label-error rate above 2%): ToolACE (Apache-2.0) plus deduplicated Glaive.

**Independent evaluation benchmark: BFCL v4 single-turn AST categories at gorilla@`6ea5797`.** It is measured clean against Glaive, has 3,475 samples and five behavior types (simple, multiple, parallel, parallel-multiple, irrelevance), and includes multiple-valid-answer gold. BFCL answers are never used for training. All BFCL samples are kept out of training, and Phase 1 builds a frozen BFCL id list.

**Multi-step evaluation (later):**

- BFCL v4 `multi_turn_*` is executable, needs no LLM user simulator, and is Apache-2.0.
- τ-bench/τ²-bench needs an LLM user simulator. Its default is a paid API, which requires approval, or the local 7B vLLM could serve as the simulator, which deviates from the published protocol.
- ToolSandbox could not be verified.

Decide on these at Phase 3.

## 6. Open items

1. **Accept the xLAM terms** on the HF account used by this machine, then rerun `make dataset-download dataset-audit`. This fills in xLAM counts, label validity, duplicates, token lengths and xLAM-vs-BFCL contamination.
2. Choose the no-tool companion: `xlam-irrelevance-7.5k`, `When2Call` or Glaive. Then download it and audit it with the same script.
3. Confirm ToolSandbox's current location, or drop it.
4. Licenses above are declared licenses. If the Enterprise track will be used commercially, have someone review them.
