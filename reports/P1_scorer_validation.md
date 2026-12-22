# P1: Scorer validation (custom evaluator vs official BFCL)

**Result: 99.998% agreement on a 43,402-case suite, and 100% on 6,950 real model predictions,** with the custom scorer in `bfcl` parse mode. The target was ≥ 99%. Every disagreement is listed below with its cause. No benchmark label was modified.

## Reference

- **Official scorer:** `bfcl_eval` installed from `ShishirPatil/gorilla@6ea5797` into an isolated `.venv-bfcl`. It pins numpy 1.26 and needed `soundfile` added: `qwen_agent` imports it, but it is not a declared dependency.
- **Calls made:** [`scripts/official_bfcl_score.py`](../scripts/official_bfcl_score.py) calls the per-entry functions used by `bfcl evaluate`:
  - `eval_runner._evaluate_single_ast_entry` for AST categories;
  - `eval_runner._evaluate_single_relevance_entry` for irrelevance categories.
- **Decoder:** the official `QwenFCHandler.decode_ast`.
- **Model registry:** Qwen2.5 is not in the registry at this commit, so the checker is given `Qwen/Qwen3-1.7B-FC`. That entry uses the same `QwenFCHandler`, and its `underscore_to_dot=False`. The registry is consulted only to decide whether `.` in function names is renamed.
- **Data:** the packaged BFCL data is byte-identical to our pinned download, checked by sha256 on 18/18 files every time the scorer runs.

## Custom evaluator

[`src/evaluation/parser.py`](../src/evaluation/parser.py) and [`src/evaluation/scorer.py`](../src/evaluation/scorer.py) are an independent re-implementation of the BFCL AST semantics on the canonical sample. On top of the verdict, they produce:

- tool selection, argument accuracy, no-tool accuracy and hallucination;
- JSON validity and JSON-Schema validity;
- the error taxonomy.

The parser has two modes.

| Mode | Purpose |
|---|---|
| `bfcl` | Replicates the official decoder. It requires `<tool_call>\n…\n</tool_call>`, silently drops blocks whose JSON is invalid, and fails the whole decode if a parsed block is not `{name, arguments: dict}`. **Used for every reported BFCL number.** |
| `lenient` | Diagnostic only. It also accepts nonstandard whitespace, unclosed final blocks, `arguments` as a JSON string, and lists of calls inside one block. Each tolerated deviation is flagged. It measures how much of the score depends on formatting |

### BFCL behaviors replicated on purpose (verified in unit tests)

- Strings are compared after lowercasing and removing spaces and `,./-_*^`.
- An `int` is accepted for a `float` parameter. `bool` is never accepted as `int`.
- BFCL's `any` type is treated as `str`.
- An argument that is absent from the gold answer is "unexpected", even if the tool schema declares it.
- A gold parameter without the `""` omit marker must be present ("missing optional").
- Variables are type-checked against the gold value's type.
- Nested dicts are checked one level deep.
- **Quirk:** for list parameters, the omit marker `""` turns into `[]`, so an empty list is accepted wherever the parameter is omittable. Found through two suite disagreements, then replicated.

### Deliberate difference (kept)

Parallel calls are matched with **maximum bipartite matching**. BFCL uses greedy first-match. Greedy can consume a prediction that fits an ambiguous gold item and then fail on a valid answer. That happens once in the suite and never in real predictions.

## Validation suite

[`scripts/build_scorer_suite.py`](../scripts/build_scorer_suite.py) builds **43,402 synthetic completions** from BFCL gold, covering all 3,475 samples and 27 variant types. No model output is involved, so using every sample does not tune anything on holdout results.

| Variant group | Variants |
|---|---|
| Correct answers | gold · alternative acceptable values or omitted optionals · reordered parallel calls · text preamble before the call · float given as int · case and punctuation changes |
| Format | no newlines inside the tag · `arguments` as a string · unclosed block · invalid JSON · untagged JSON |
| Wrong answers | other offered tool · hallucinated tool · dropped required argument · extra argument · wrong value · number given as string · duplicate call · dropped parallel call · text only |
| No-tool samples | text · call · call without newlines · invalid-JSON call · args as string · untagged JSON |

### Agreement

| | Cases | Agreement | Custom ✓ / official ✗ | Custom ✗ / official ✓ |
|---|---|---|---|---|
| **Custom, `bfcl` mode** | 43,402 | **99.998%** | 1 | 0 |
| Custom, `lenient` mode | 43,402 | 78.67% | 7,009 | 2,248 |
| **Real predictions, native prompt (`bfcl` mode)** | 3,475 | **100%** | 0 | 0 |
| **Real predictions, BFCL prompt (`bfcl` mode)** | 3,475 | **100%** | 0 | 0 |
| Real predictions, lenient mode (each condition) | 3,475 | 99.97% | 0 | 1 |

In `bfcl` mode, agreement is 100% on every variant and category except `gold_reordered` / `parallel`: 439 of 440.

### Every disagreement, investigated

| # | Case | Custom | Official | Cause | Action |
|---|---|---|---|---|---|
| 1 | `parallel_178`, `gold_reordered` | ✓ | ✗ | Gold call 0 accepts `company_name` ∈ {Microsoft, Apple}. BFCL's greedy matcher assigns an Apple prediction to it, then cannot match the rest. A one-to-one valid assignment exists | Kept (D-013). Bipartite matching is the correct unordered semantics |
| 2–3 | `parallel_44`, `parallel_multiple_117`, `wrong_value` (`amenities: []`) | ✗ | ✓ | BFCL list-checker quirk: the omit marker `""` becomes `[]` | **Fixed:** replicated |
| real-1 | `live_irrelevance_257-56-0`, both prompt conditions, **lenient mode only** | ✗ | ✓ | The model printed tool *definitions* inside `<tool_call>` tags. The official decoder raises, which counts as "no call", which counts as correct for irrelevance. Lenient mode counts it as an attempted call | None. Lenient mode is diagnostic only |

The lenient-mode suite disagreements are all intended format leniency (each about 2,351 cases): `gold_no_newline`, `gold_args_as_string`, `unclosed_block`, `nt_call_no_newline`, `nt_args_as_string`.

### Benchmark ceiling found by the suite

The official scorer rejects **15 of the 2,351 canonical gold answers (0.64%)**, and the custom scorer agrees on all 15:

- **9 `value_error:dict_value`.** BFCL compares nested dict values against the option list with no type awareness, so a list-typed nested field such as `["age"]` can never match: `simple_python_96`, `multiple_119`, `live_simple_165-98-0`, `live_simple_189-114-0`, `live_multiple_63-25-0`, `live_multiple_64-26-0`, `live_multiple_121-46-0`.
- **5 gold-label anomalies.** Required parameters are missing from gold (`live_simple_106-63-0`, `live_simple_112-68-0`, `live_multiple_507-149-4`, `live_multiple_964-207-0`), an unexpected parameter is present (`live_multiple_862-181-3`), or an expected parameter is missing (`live_multiple_1038-265-0`).
- **2 greedy-order artifacts** in `parallel_multiple` (`_12`, `_26`). Their alternative answer passes.

These samples were **not removed or edited**. They stay in the frozen holdout, and the numbers above put the ceiling at about 99.4% for "gold-shaped" answers. Separately, 90 BFCL samples (84 in the holdout) have gold that violates its own JSON Schema. The baseline scores 41.7% on those 84, compared with 71.1% on the rest ([P1_error_analysis.md](P1_error_analysis.md)).

### Generator sanity check (official vs intended verdict)

This checks the suite generator, not the scorer. Where the official verdict differs from the intended one, the generator's intent was wrong or BFCL is stricter by design:

- format variants such as `gold_no_newline` and `gold_args_as_string`, which BFCL rejects;
- 7 `wrong_value` perturbations stayed acceptable. 5 were boolean flips where the gold accepts both values, and 2 were empty lists accepted by the list quirk.
- 7 `string_case_punct` variants:
  - 5 are samples already in the 15-case ceiling;
  - 2 hit BFCL's *variable* path. A string supplied for an integer-typed parameter (`'dontcare'`) is compared exactly, with no standardization, so `'DONTCARE.'` fails. This behavior is replicated.
- The 15 ceiling cases above.

## Reproduce

```bash
.venv/bin/python -I scripts/build_scorer_suite.py
.venv/bin/python -I scripts/compare_scorers.py results/P1_scorer_suite.jsonl results/P1_scorer_suite
```

Outputs:

- `results/P1_scorer_suite.agreement.json`, with breakdowns by mode, variant and category;
- `results/P1_scorer_suite.disagreements.jsonl`;
- `results/P1_real_scorer_agreement.json`.

The suite and the official-verdict JSONL files are regenerable and git-ignored.
