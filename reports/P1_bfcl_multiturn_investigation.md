# P1: BFCL v4 multi-turn as the Phase 3 benchmark (investigation only, nothing implemented)

Source: `bfcl_eval` @ `gorilla 6ea5797`. I read `eval_checker/multi_turn_eval/` (checker, executor, simulator classes) and the `BFCL_v4_multi_turn_*` data.

**Verdict:** a **good fit as the held-out multi-step benchmark**. It is stateful, deterministic, scripted (no user simulator) and free (no paid API).

It is **not usable as-is for GRPO training**:

- it executes model output with `eval`;
- simulator state lives in globals;
- the reward is a sparse per-turn binary;
- its 800 entries are 4 variants of the same 200 scenarios, which must stay evaluation-only.

Phase 3 should build its own training environment and keep BFCL multi-turn frozen for evaluation.

## What it is

| | |
|---|---|
| Categories | `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`; 200 entries each |
| Underlying tasks | **200 scenarios**. All four categories share the same scenario and class distribution and differ by perturbation |
| Simulated APIs (pure Python) | GorillaFileSystem (50 entries), VehicleControlAPI (50), TradingBot (50), TravelAPI (50), MessageAPI (40), TwitterAPI / posting (39), TicketAPI (31), MathAPI (25) |
| Turns per entry | base: mean 3.7, max 7. miss_*: mean 4.7, max 8 |
| Gold calls per entry | mean 5.7 (long_context 6.0); max 10 (long_context 35) |
| Gold format | Per turn, a list of Python call strings, e.g. `["cd(folder='document')", "mkdir(dir_name='temp')", …]` |
| User turns | **Scripted** (`question` holds one message list per turn). No LLM user simulator |
| License | Apache-2.0 |

## Requirement check

| Requirement | Supported? | Evidence and notes |
|---|---|---|
| **Stateful tool execution** | **Yes** | Each class keeps state, loaded from `initial_config` via `_load_scenario`. Calls mutate it: a file system tree, trading orders, bookings |
| **Multi-step tasks** | **Yes** | Several turns, each needing several calls. The model must chain calls within a turn (read, then act) |
| **Deterministic task validation** | **Yes, with caveats** | Classes seed their own `random.Random` from fixed scenario seeds (141053, 1053520, 200191), so execution is deterministic for a given call sequence. After each turn: (1) a **state check** compares every instance's public attributes with the gold trajectory's instance; (2) a **response check** requires the gold calls' execution outputs to be a subset, in any order, of the model's outputs. Different valid paths reaching the same state are accepted, *but* the model must also produce the gold read outputs, so validation is partly path-dependent |
| **Failure recovery** | **Partly** | Invalid calls return error strings (`"Error during execution: …"` or class-specific errors), so the model can observe a failure and retry. `miss_func` withholds a needed function until a later turn, where the model must recognize it cannot proceed. `miss_param` omits needed information, where the model must ask rather than guess. **There is no configurable fault injection**: no transient failures, latency or cost |
| **Execution-based rewards** | **Possible, but sparse** | Natural rewards are the per-turn pass/fail and the whole-entry pass/fail. Partial credit (turns passed, state-diff size, call efficiency against the gold call count) would need our own reward code on top of the executor |
| **No paid external APIs** | **Yes** | The 8 multi-turn classes import only the standard library and `mpmath` (local arbitrary-precision math, in `math_api.py`). `gorilla_file_system.py` imports `subprocess` but never uses it. The only network-dependent class (`web_search.py`: `requests`, SerpAPI) belongs to the separate `web_search` category, and the memory classes belong to the `memory` category. No user simulator is needed |

## Problems to solve before any RL use

1. **Unsafe execution.** Model call strings run through Python `eval(...)`, guarded only by a short blocklist (`kill`, `exit`, `remove`, `popen`, …). RL rollouts must not do this. Parse each call into `(method, kwargs)` and dispatch with `getattr` on a whitelisted instance, inside a subprocess with resource limits.
2. **Global state reuse.** Instances are cached in module `globals()` under a key built from model name and entry id. A second rollout of the same entry would **reuse mutated state**. GRPO needs a fresh `class_()` plus `_load_scenario(deepcopy(config))` for every rollout.
3. **Sparse reward.** It is binary per turn, and entries have up to 8 turns. A 1.5B model's success rate is likely very low at first, which risks zero variance within a group (P4-B calibration).
4. **Training on the benchmark.** All 800 entries derive from 200 scenarios. Training on any of them contaminates every multi-turn category. **They stay evaluation-only.** Training tasks should come from our own Phase 3 environment.
   - Reusing BFCL's simulator *classes* (Apache-2.0) with new scenarios is possible, but it would contaminate the tool-family level. If done, report it as in-distribution tools and evaluate unseen-tool generalization separately.
5. **Inference loop.** Multi-turn evaluation needs an agent loop: generate, execute, append the tool response, repeat until the model stops calling (BFCL caps steps per turn), then append the next scripted user turn. Our single-turn vLLM pipeline needs this loop with the native Qwen template: `role: tool` turns render as `<tool_response>` inside a user turn.

## Recommendation for Phase 3 (pending approval)

- **Evaluation:** BFCL v4 multi-turn (all 4 categories, 800 entries), frozen and scored with the official `multi_turn_checker`, in the same way the single-turn scorer was validated.
- **Training environment:** the planned custom deterministic personal and enterprise environment (10–15 tools) with safe dispatch, per-rollout reset, configurable failures, latency and cost, and graded task validators. It gives what BFCL lacks: fault injection, cost signals, dense partial credit and training tasks disjoint from evaluation.
- **Optional:** τ²-bench, only with a local user simulator, reported as a deviation from its protocol.
