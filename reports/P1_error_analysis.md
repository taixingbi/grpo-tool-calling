# P1: Error analysis of the Qwen2.5-1.5B-Instruct baseline

Scope: the **943 failures** (by official verdict) on the frozen holdout, native prompt (n = 3,175, accuracy 70.3%). Per-sample rows are in [`results/P1_error_analysis.csv`](../results/P1_error_analysis.csv), which also covers dev-split failures.

Each failure gets exactly one category, using precedence:

> truncation > formatting > unnecessary call > missing call > hallucinated tool > call-count error > wrong tool > missing required > invalid type > wrong value

All flags that fire are kept in `error_flags`.

## Failure distribution

| Category | Failures | Share of failures | Share of holdout |
|---|---|---|---|
| **Unnecessary tool call** (called a tool on a no-tool prompt) | 393 | **41.7%** | 12.4% |
| **Incorrect argument value** | 379 | **40.2%** | 11.9% |
| Incorrect tool selection | 52 | 5.5% | 1.6% |
| Parallel-call error (wrong number of calls) | 49 | 5.2% | 1.5% |
| Missing tool call | 35 | 3.7% | 1.1% |
| Invalid argument type | 12 | 1.3% | 0.4% |
| Missing required argument | 8 | 0.8% | 0.3% |
| Hallucinated tool (in call-required samples) | 8 | 0.8% | 0.3% |
| Output formatting error | 5 | 0.5% | 0.2% |
| Context or generation truncation | 2 | 0.2% | 0.1% |

### By category

| Error \ category | irrel. | live_irrel. | live_mult. | live_par. | live_par_mult. | live_simple | multiple | parallel | par_mult. | simple_py |
|---|---|---|---|---|---|---|---|---|---|---|
| unnecessary_tool_call | 71 | 322 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| incorrect_argument_value | 0 | 0 | 235 | 3 | 4 | 48 | 23 | 14 | 24 | 28 |
| incorrect_tool_selection | 0 | 0 | 49 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| parallel_call_error | 0 | 0 | 14 | 0 | 4 | 1 | 3 | 16 | 11 | 0 |
| missing_tool_call | 0 | 0 | 26 | 0 | 0 | 7 | 0 | 0 | 0 | 2 |
| invalid_argument_type | 0 | 0 | 7 | 0 | 0 | 1 | 0 | 0 | 0 | 4 |
| missing_required_argument | 0 | 0 | 1 | 0 | 0 | 5 | 1 | 0 | 0 | 1 |
| hallucinated_tool | 0 | 0 | 2 | 0 | 0 | 2 | 0 | 2 | 2 | 0 |
| output_formatting_error | 0 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 1 | 1 |
| truncation | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |

Two categories, `live_irrelevance` and `live_multiple`, hold **59%** of all failures (557 of 943).

## Findings by failure type

### 1. Unnecessary tool calls (393): the model calls when it should not

- **322 (82%) called a tool that was offered.** This is a relevance misjudgment. For example, `irrelevance_0` asks for a triangle's area, only a BMI tool is offered, and the model calls `calculate_triangle_area` anyway.
- **71 (18%) invented a tool that was not offered.** This is why the hallucination rate is 17.8–19.4% of calls on the irrelevance categories, compared with 0–3% elsewhere.
- **15 also produced a text answer** before calling.
- No-tool accuracy is 61.8%. The BFCL prompt, which has no default system prompt, raises `live_irrelevance` by 6.7 points, so the model's tendency to call is prompt-sensitive.

### 2. Incorrect argument values (379): semantic, not syntactic

| Sub-reason | Count | Meaning |
|---|---|---|
| Wrong value | 330 | Grounding or extraction error |
| Missing expected parameter | 38 | BFCL expects an optional parameter that the query implies, e.g. `return_type="dictionary"` or `details=true` |
| Unexpected parameter | 11 | Several are gold-label omissions, e.g. a `show_date` the query states but the gold lacks |

Wrong values seen in practice:

- **Unit conversion:** "50 mH" should be `0.05`.
- **Reading the wrong number:** `height` 65 vs 70; `land_area` 850,000 vs 8,500,000.
- **Interpretation:** an "open until 11 PM" style question answered with 24 instead of 23.
- **Formats:** enum and date formats, and implicit defaults in the SGD-derived `live_multiple` schemas.

235 of these failures are in `live_multiple`. That category has real-user prompts, 1–37 tools, and enum-heavy schemas (34% of calls).

### 3. Incorrect tool selection (52), almost all in `live_multiple`

These are reasoning errors among similar tools. Examples: "3 friends gave me 10 euros each" calls `add(10, 3)` instead of `multiply`; a size-discrepancy complaint calls `order_status_check` instead of `get_product_details`.

### 4. Parallel-call errors (49): 25 too few calls, 24 too many

The extra calls are mostly in `multiple` and `live_multiple`, where the model also calls a distractor tool: "fastest route … for a chess championship" adds a `chess_club_details.find` call. These are over-calls, the efficiency failure that RQ4 targets.

### 5. Missing tool calls (35)

The model answers in text when a call is required. One example: "probability of a full house" is answered in prose, while a `poker_probability.full_house` tool was offered.

### 6. Type, required-argument, hallucination, format and truncation errors (35 together, 3.7%)

- **Types (12):** mostly BFCL's strict nested-type check, e.g. integers in a list where gold has floats (`[12, 15, …]` vs `[12.0, …]`). That is partly a benchmark artifact.
- **Missing required (8):** the model drops a required argument it could infer, such as `sides_per_die=6`.
- **Hallucinated tools (8):** the model treats enum values of a single `record` tool as separate function names (the `live_simple` classification tasks).
- **Formatting (5) and truncation (2):** the truncations are repetition loops that hit 4,096 tokens.

**Formatting is not the bottleneck.** JSON validity is 99.6%, and lenient parsing changes accuracy by −0.03 points.

### Benchmark artifacts (not model errors)

- **49 failures (5.2%)** fall on the 84 holdout samples whose gold violates its own JSON Schema. Accuracy there is 41.7%, vs 71.1% elsewhere. Of these, 31 are argument-value failures, many of them `'dontcare'`-style values.
- **15 samples** cannot be passed even with the canonical gold ([P1_scorer_validation.md](P1_scorer_validation.md)).

These samples are kept, because labels are not modified. Later phases will report accuracy both with and without them as a sensitivity check.

## Which failures suit SFT, and which suit execution-based GRPO

| Failure | Share | SFT | Execution-based GRPO | Notes |
|---|---|---|---|---|
| Unnecessary tool calls | 41.7% | **Primary**: needs explicit no-tool / irrelevance demonstrations | Secondary: an abstention reward is cheap to verify, but risks rewarding abstention everywhere | **xLAM has zero no-tool samples.** SFT on xLAM alone is likely to *worsen* this category. No-tool data is mandatory in P2 |
| Wrong argument values: extraction, conventions | ~25% (est.) | **Primary**: xLAM teaches argument extraction across 3.6k APIs; conventions are learnable from demonstrations | Limited | Includes BFCL conventions such as implied optional parameters |
| Wrong argument values: reasoning (units, arithmetic, dates, grounding) | ~15% (est.) | Partial | **Primary** where outcomes are verifiable: execution reward in the Phase 3 environment | Not verifiable on single-turn BFCL itself |
| Incorrect tool selection among similar tools | 5.5% | Helpful (xLAM offers about 2.8 tools per sample, with distractors) | **Primary**: a task-success reward separates near-miss tools | Mostly `live_multiple` |
| Over-calling (extra parallel calls) | ~2.5% | Partial | **Primary**: redundant-call and cost penalties (RQ4) | Must not push the model into under-calling |
| Under-calling and missing calls | ~4.5% | **Primary**: xLAM's 31.5k parallel samples | Secondary | |
| Types, required args, hallucinated names, formatting, truncation | ~3.7% | **Primary**: formatting and schema-faithfulness are SFT-easy | n/a | Small. SFT gains here should not be mistaken for semantic gains (RQ1) |
| Benchmark artifacts | ~5% | n/a | n/a | Report with and without them |

The two argument-value rows are rough estimates from manual review of examples, not a measured split.

**What follows for Phase 2:**

1. The no-tool data mix is the single most important SFT design choice. Ablate it on the dev split, never on the holdout.
2. Report SFT gains per category and per error type. Gains concentrated in formatting, types or counts are formatting gains; gains in tool selection and argument values are semantic gains (RQ1).
3. Most of the remaining semantic errors (reasoning-heavy argument values, near-miss tool selection, over-calling) are the target for execution-grounded GRPO in Phases 3–4. They need an environment where correctness can be checked by execution.
