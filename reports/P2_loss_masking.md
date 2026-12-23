# P2 · Assistant-only loss masking for the Qwen2.5 native tool-calling template

**Result: implemented and validated before any training started.**
- 17 token-level tests pass (`tests/test_masking.py`).
- 0 token-boundary inconsistencies across all 20,400 tokenized training rows (smoke and E1–E4) and the 800 validation rows.
- 0 rows over the length limit.

## Problem

The Qwen2.5-1.5B-Instruct chat template (`tokenizer_config.json` @ `989aa79`, sha256 `cd8e9439…`) has no `{% generation %}` markers. So `return_assistant_tokens_mask` and TRL's `assistant_only_loss` cannot locate assistant tokens (D-007).

## Method (`src/training/masking.py`)

For each assistant turn *i* to be learned:

```
prefix_i = render(messages[:i],   add_generation_prompt=True)   # … "<|im_start|>assistant\n"
full_i   = render(messages[:i+1])                               # prefix_i + reply + "<|im_end|>\n"
supervised text = full_i[len(prefix_i) : -1]                    # reply + "<|im_end|>", not the final "\n"
```

- The code asserts that the template is prefix-stable and that the turn ends in `<|im_end|>\n`. Either failure raises `TemplateError`.
- **Token ids are built segment by segment**: masked text and supervised text are tokenized separately and concatenated. So the masked prefix is token-identical to the prompt vLLM sees at inference, and no token can straddle the mask boundary.
- As a diagnostic, the code also checks whether tokenizing the whole text gives the same ids (`boundary_consistent`). It does for every row we built.
- **Labels:** supervised tokens keep their id; everything else is `-100`. The collator pads with `<|endoftext|>` (151643), with label `-100` and attention mask 0.
- **Never truncates.** A row longer than `max_seq_length` (2048) raises `TooLong`, and the mixture builder drops it and counts it. None was dropped: the longest row is 1,833 tokens.
- **Loss normalization.** The HF Trainer (transformers 4.57.6) averages loss over all supervised tokens in one optimizer step (16 rows). A short no-tool reply therefore weighs less than a long parallel call.

## What is and is not supervised

| Span | Supervised? | Test |
|---|---|---|
| System prompt (default or custom) | no | `test_everything_before_target_is_masked`, `test_custom_system_prompt_masked` |
| Tool definitions (`# Tools … <tools>…</tools>` block) | no | `test_everything_before_target_is_masked` |
| User turns | no | same |
| Tool execution results (`<tool_response>` inside a user turn) | no | `test_tool_response_masked_multi_turn` |
| Assistant header `<|im_start|>assistant\n` | no | prefix equals the inference prompt |
| Assistant tool calls (`<tool_call>…</tool_call>`, all parallel calls) | **yes** | `test_tool_call_target_exact_tokens`, `test_parallel_calls_all_supervised` |
| Assistant direct answers and clarifying questions | **yes** | `test_direct_answer_and_clarification_targets` |
| Terminator `<|im_end|>` (151645) | **yes**: the model must learn to stop | `test_tool_call_target_exact_tokens` |
| Template newline after `<|im_end|>` | no (never generated) | same |
| Padding | no (label `-100`, attention 0) | `test_padding_masked` |
| Earlier assistant turns in multi-turn history | default no (`supervise="last"`); yes with `supervise="all"` | `test_tool_response_masked_multi_turn` |
| Over-length rows | dropped, never silently truncated | `test_truncation_never_silent` |

Further tests:
- A no-tool sample without target text is rejected.
- The no-tools template variant works.
- The decoded supervised span parses back to the gold calls with the **Phase 1 evaluator's parser**, in both `bfcl` and `lenient` mode (`test_supervised_target_parses_with_phase1_evaluator`).
- Across every validation sample of all four pools:
  - the masked prefix equals the inference prompt;
  - the supervised span ends in `<|im_end|>` and contains no `<|im_start|>`;
  - the gold calls or text round-trip.

## Token-level example (single call; ids from the real tokenizer)

```
idx  token            id      label
160  '<|im_end|>'     151645  -100     (end of user turn)
161  '\n'             198     -100
162  '<|im_start|>'   151644  -100
163  'assistant'      77091   -100
164  '\n'             198     -100
165  '<tool_call>'    151657  LOSS     <- first supervised token = len(tokenize(inference prompt))
166  '\n'             198     LOSS
167  '{"'             4913    LOSS
 …   'name' '":' ' "' 'get' '_weather' '",' ' "' 'arguments' '":' ' {"' 'city' '":' ' "' 'Paris'
182  '"}}\n'          95642   LOSS
183  '</tool_call>'   151658  LOSS
184  '<|im_end|>'     151645  LOSS     <- terminator supervised
185  '\n'             198     -100     <- template newline, not generated
```

That is 186 tokens in total; 20 are supervised (10.8%). Over the E1 mixture, 270,394 of 2,717,570 tokens (9.9%) are supervised. The system prompt and tool definitions dominate the remainder.

## Cross-version consistency

Tokenization runs on the CPU host (transformers 5.27.1). The GPU host (transformers 4.57.6) trains on the exact token ids, which are hash-checked on the node (`data/manifests/derived/p2_mix_*.json`). Evaluation prompts were rendered with the same template and tokenizer files (P1, sha `4ce9f55a…`), so training and inference contexts are identical by construction. On the node, `sft_train.py` re-asserts on the first 50 rows that labels end in `<|im_end|>` and fit within `max_seq_length`.
