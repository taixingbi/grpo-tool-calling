# P1-E2 — Why the native tool-calling format beats the routing prompt (frozen Qwen2.5-1.5B)

**Design:** every condition sees the **same requests and the same candidate tools** (ids, names, descriptions, order); weights and decoding (greedy) are the same. Only the interface changes.
- **Evaluation set:** P1-E confirm core composite (1,491 items).
- **Code:** [`routing/conditions.py`](../paper1-tool-routing/routing/conditions.py).
- **Scoring:** always on the Tool ID. For conditions in which the model writes a name, the name is mapped back to its candidate's ID.
- **No tool is executed.** In the native format the model also writes arguments. They are ignored for scoring but counted in the efficiency figures.

## 1. Conditions

| Condition | Template | Tools rendered as | Model writes | No-call expressed as |
|---|---|---|---|---|
| `R_id` (P1-C routing prompt) | routing system + user list | `- <id>: <name> - <description>` | opaque Tool ID | `NO_CALL` |
| `R_name` | routing | `- <name>: <description>` | tool name | `NO_CALL` |
| `RJ_name` | routing | native-style JSON function objects | tool name | `NO_CALL` |
| `N_name` (P1-C native) | Qwen chat template `<tools>` block | JSON function schemas | `<tool_call>{"name": …}` | no `<tool_call>` |
| `N_id` | Qwen chat template | schemas with name = opaque ID, description = "name: description" | `<tool_call>` with the ID | no `<tool_call>` |
| `N_name_nc` | Qwen chat template + system instruction | JSON function schemas | `<tool_call>` | no call, or `NO_CALL` |

Every condition is also run with **constrained decoding** (vLLM structured outputs) over the candidate identifiers. Constrained decoding separates "could the model produce a valid identifier" from "which tool would it choose".

## 2. Confirm results

| Condition | Joint (greedy) | NO_CALL acc. | Correct tool | Wrong tool | Invalid output | Forced-choice selection accuracy (tool items) | AUROC of P(call) | Prompt tokens | Output tokens* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R_id | 68.3 | 35.7 | 80.4 | 15.8 | 2.0 | 83.5 | 0.867 | 370 | 6 |
| R_name | 79.1 | 58.9 | 86.5 | 5.1 | 0.7 | 92.9 | 0.859 | 316 | 4 |
| RJ_name | 78.0 | 62.1 | 83.9 | 5.7 | 0.7 | 92.2 | 0.852 | 467 | 4 |
| N_name | 76.8 | 33.9 | 92.6 | 3.5 | 5.6 | 95.1 | 0.858 | 583 | 38 (45 uncapped) |
| N_id | 56.5 | 37.2 | 63.7 | 6.9 | 19.9 | 87.9 | 0.854 | 634 | 39 |
| N_name_nc | 80.3 | 43.1 | 93.9 | 3.8 | 2.3 | 94.9 | 0.893 | 610 | 34 |

\* **Output tokens** are the greedy output capped at 48 tokens. The single-stream run without a cap generated 44–46 tokens on average for the native format, mostly arguments.

## 3. Controlled contrasts (paired bootstrap over requests, 95% CI; McNemar p)

| Contrast (a − b) | Δ joint | 95% CI | p |
|---|---:|---|---:|
| native vs routing (N_name − R_id; P1-C reported +8.8) | **+8.5** | [+5.9, +10.8] | < 1e-6 |
| identifier: name vs opaque ID, routing list (R_name − R_id) | **+10.7** | [+8.4, +13.0] | < 1e-6 |
| schema rendering: JSON vs bullet list (RJ_name − R_name) | −1.1 | [−2.7, +0.5] | 0.21 |
| chat-template tools + `<tool_call>` output vs routing JSON (N_name − RJ_name) | −1.2 | [−3.6, +1.3] | 0.36 |
| identifier inside native: opaque ID vs name (N_id − N_name) | **−20.3** | [−22.7, −17.9] | < 1e-6 |
| constrained vs unconstrained, routing IDs | +1.3 | [+0.7, +1.9] | < 1e-4 |
| constrained vs unconstrained, native | +0.6 | [−0.3, +1.5] | 0.28 |
| explicit NO_CALL instruction, routing | +3.5 | [+2.1, +4.9] | < 1e-5 |
| explicit NO_CALL instruction, native | +3.5 | [+1.8, +5.2] | < 1e-4 |

**Decomposition** of the +8.5 pp native gain:

| Step | Effect |
|---|---|
| Opaque ID → name (routing list) | **+10.7** |
| Bullet list → JSON schema | −1.1 (n.s.) |
| Routing template → Qwen tool template with `<tool_call>` | −1.2 (n.s.) |
| **Sum** | **+8.4** |

## 4. Interpretation

1. **The gain is the identifier, not the chat template or the schema.**
   - **Names vs IDs:** letting the model answer with the tool's *name* instead of a random opaque ID accounts for all of the native advantage (+10.7 pp).
   - **Other interface changes:** JSON schemas and the native chat template add nothing measurable on top.
   - **The same holds inside the native template:** with opaque IDs it collapses (−20.3 pp). It emits invalid IDs 19.9% of the time.
2. **The gain is semantic selection, not only output validity.**
   - **Constrained to valid identifiers,** the model still picks the right tool far less often with opaque IDs: forced-choice accuracy 83.5% (IDs) vs 92.9% (names) in the routing template, 87.9% vs 95.1% in the native template.
   - **Invalid outputs are a minor part:** constrained decoding recovers only +1.3 pp for routing IDs.
   - **The main effect:** a semantic identifier anchors the choice. Copying a 7-character random string separates the decision from the tool's meaning, and this interacts with position (the routing-ID prompt has the large position effect in P1-E3; the native format has almost none).
3. **The native format is worse at NO_CALL, not better.**
   - **NO_CALL accuracy** is 33.9%, below every routing variant. On NO_CALL items it often "calls" a tool name that does not exist (5.6% invalid overall).
   - **Its call / no-call discrimination (AUROC) is the same as routing.** What differs is the default decision point, which the P(call) threshold of P1-E1 repairs.
4. **Description content and prompt length are not the explanation.**
   - **Descriptions are identical** across conditions (no condition truncates more than 1 in 80,000 descriptions).
   - **Prompt length runs opposite to accuracy:** the best routing variant, R_name, has the shortest prompt (316 tokens).

## 5. Efficiency consequences

**Prompt size:** native prompts are 58% longer than routing-ID prompts (583 vs 370 tokens at K ≈ 10).

**Arguments:** the model writes arguments (≈ 45 tokens) unless generation is stopped after the name.

| Single-stream latency, K = 10, 1.5B on one RTX 3090 | P50 |
|---|---:|
| Routing prompt | 87 ms |
| Native format, full generation | 345 ms |
| Native format, stopped after the name (estimate) | ≈ 180 ms |

The estimate is a per-token linear fit, not a measurement. The router does not need the arguments, so production use should stop generation after the name.

## 6. Answer

**Why does native tool-calling format outperform the routing prompt?**

Because it makes the model write the tool's **name**, not an opaque Tool ID:
- **Names alone, in a plain routing prompt** (R_name), give the same gain as the native format (+10.7 vs +8.5 pp).
- **The rest of the native interface** (chat-template tools block, `<tool_call>` syntax) contributes nothing on joint accuracy and hurts NO_CALL.
- **The source of the improvement** is semantic tool selection anchored by a meaningful identifier, not output formatting.

**Practical recommendation** for a small router:
- show or accept tool names (mapped back to IDs);
- constrain decoding to the valid identifiers;
- calibrate the call decision (P1-E1).

**Limitation:** one model family (Qwen2.5), whose chat template was trained on this native format. Other models may differ.
