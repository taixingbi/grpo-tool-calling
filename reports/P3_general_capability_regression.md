# P3 · General-capability regression baseline

**Summary.**
- **The suite:** a small, independent regression suite (700 prompts, evaluation only, never training data) was run on base and E2 in the same window with greedy decoding (D-039).
- **E2 loses 7.0 pp on GSM8K arithmetic reasoning** (82.5% → 75.5%; 8 fixed / 22 broken; exact McNemar p = 0.016). This confirms that the general-answer drift Phase 2 saw as a 6% probe-loss increase is a real capability regression.
- **Other suites, none significant:**
  - instruction following: −2.7 pp;
  - GSM8K with tools present: −10 pp (n = 50);
  - factual QA: +2.5 pp.
- **With tools present,** neither model calls tools on general questions.
- **Use from here:** this is the baseline that GRPO checkpoints must not fall below.

## Suite

| Suite | n | Source (pinned) | Prompt | Scoring |
|---|---|---|---|---|
| `gsm8k` | 200 | `openai/gsm8k@740312a` test, seeded sample | question + "solve step by step, final answer as '#### n'" | last number in the response equals gold (primary); strict `####` reported |
| `nq_open` | 200 | `google-research-datasets/nq_open@5dd9790` validation | "Answer with a short phrase only" | a normalized gold alias is contained (primary); exact match of the first line reported |
| `ifeval` | 150 | `google/IFEval@966cd89`, sampled from the 446 prompts whose instructions are all checkable (21 of 25 types) | prompt as-is | strict prompt level (all instructions satisfied); instruction level reported |
| `tools_nq` | 100 | NQ-Open (disjoint items) | environment system prompt + all 15 tools + the NQ question | correct **and** no tool call |
| `tools_gsm` | 50 | GSM8K (disjoint items) | system prompt + tools + GSM8K question | correct with no tool call; tool-call rate reported |

- **Generation:** single turn, greedy, ≤ 1,024 tokens (64 for NQ, 1,536 for IFEval).
- **Prompt file:** `data/processed/p3/general_prompts.jsonl` (`01216569…`, seed 3201).
- **IFEval checks** are a re-implementation of the official strict checks (`src/evaluation/ifeval_lite.py`). Sentence counting, response-language detection and capital-word frequency are excluded, as is the langdetect part of the case checks, because they need nltk/langdetect.

## Results

| Suite | Base | E2 | Δ pp | fixed / broken | McNemar p |
|---|---|---|---|---|---|
| GSM8K (flexible) | 82.5% [77.2, 87.8] | 75.5% [69.5, 81.5] | **−7.0** | 8 / 22 | **0.016** |
| GSM8K (strict `####` format) | 7.5% | 6.0% | −1.5 | | |
| NQ-Open (contains) | 16.0% [10.9, 21.1] | 18.5% [13.1, 23.9] | +2.5 | 8 / 3 | 0.23 |
| NQ-Open (exact match) | 11.0% | 11.5% | +0.5 | | |
| IFEval (strict, prompt level) | 41.3% [33.5, 49.2] | 38.7% [30.9, 46.5] | −2.7 | 10 / 14 | 0.54 |
| IFEval (instruction level) | 50.0% | 49.1% | −0.9 | | |
| NQ with tools present (correct, no call) | 17.0% | 17.0% | 0.0 | 2 / 2 | 1.0 |
| GSM8K with tools present | 56.0% | 46.0% | −10.0 | 4 / 9 | 0.27 |

Normal-approximation 95% intervals for single rates.

| Tool calls on general questions | Base | E2 |
|---|---|---|
| NQ with tools | 0% | 0% |
| GSM8K with tools (`calculate` would be legitimate) | 10% | 14% |

- **Truncation at the token limit:** 16 (base) and 10 (E2) of 700 responses; all GSM8K/IFEval items are kept and scored as written.
- **GSM8K with tools present scores lower than plain GSM8K for both models** (56% vs 82.5% for base): the tool-calling system prompt and schemas distract from chain-of-thought. A `calculate` call counts as incorrect here because single-turn scoring cannot execute it.

## Interpretation

- **The arithmetic regression is moderate but significant.** It matches Phase 2's mild drift on the general-answer probe (loss 0.654 → 0.695). The likely cause is the SFT mixture: xLAM call targets and When2Call refusals, no general reasoning data.
- **The other differences are within noise.** n = 150–200 detects only about ±8 pp. The suite is a regression guard, not a precise capability measurement.
- **Use in Phase 4:** run the same suite (same prompts, decoding and hashes) on every GRPO checkpoint selected on dev. Flag any GSM8K or IFEval drop beyond the E2 level as a regression. Selection itself must not use this suite.

## Limitations

- **Small samples:** about 4–6 pp standard error per suite.
- **IFEval is a strict subset** (21 types), and the absolute numbers are not comparable with published IFEval scores.
- **NQ-Open "contains" is lenient;** exact match is reported next to it.
- **No safety or refusal-calibration suite is included.** E2's environment results suggest over-refusal, which a dedicated over-refusal probe would measure better.
