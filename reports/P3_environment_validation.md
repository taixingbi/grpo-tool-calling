# P3 · Environment validation

**Summary.**
- **All 12 quality gates pass,** on the 80-task pilot first (before the full set was expanded) and then on all 1,154 tasks (pilot + full).
- **The oracle solves every task.**
- **Known-bad and alternative trajectories:** all 1,503 known-incorrect trajectories fail; all 367 alternative valid trajectories pass.
- **Determinism and isolation:** traces are identical across repeated runs and fresh processes. No failed operation ever changed state, and model-produced content has no path to code execution.
- **Defects found and fixed before any model saw the full set:**
  - **validator holes, found by the gates and reward-hacking probes:** 5 (listed below);
  - **pipeline defect:** 1 (phrasing crossing splits);
  - **validator issues, found by reading pilot model outputs:** 2 (D-040).
- **Real model traces:** replaying all 160 recorded pilot episodes reproduced every trace exactly.

Gate script: `scripts/p3_validate_env.py` → `results/P3_env_validation.json` (full) and `results/P3_env_validation_pilot.json`. Unit tests: `tests/test_env.py` (32), `tests/test_p3_pipeline.py` (3).

## Gates

| Gate (brief) | Method | Result |
|---|---|---|
| G1 Oracle succeeds on all valid tasks | Scripted oracle per task, executed through `execute_tool` | **1,154 / 1,154** (pilot 80/80 first) |
| G2 Known incorrect trajectories fail | 1,503 family-specific negatives, 46 labels: wrong entity, hedged answer, wrong aggregation / window / service, reversed units, wrong week / hour, default duration when another was asked, duplicate create, wrong source tool, no-date-filter, partial retrieval, included-February invoice, fake success, misused tool, unnecessary clarification, gave up after a transient error, blind resolve, wrong branch, fabricated record, retry loop on a permanent failure, … | **0 wrongly pass** |
| G3 Alternative valid trajectories pass | 367 alternatives, 16 labels: mental arithmetic vs `calculate`, `calculate` vs `convert_units`, creating in the city's own time zone vs converting first, explicit UTC, search by sender vs keyword, invitation email vs calendar, alert email vs status, day-by-day vs range search, one retry before reporting a permanent failure, extra expensive calls | **0 wrongly fail** |
| G4 Same seed → identical results | Oracle traces hashed (wall-clock excluded): twice in-process, and in a fresh `python -I` process with a different `PYTHONHASHSEED`; random failure injection at rate 0.3 twice with the same seed | identical in all three; a different seed changes 93 of the first 200 traces (the injection really is seeded) |
| G5 Instances share no mutable state | Two instances of the same task: write in one, then compare the other's state hash; mutate the dict returned by `get_state()`; reset after another instance wrote | 210/210 checks |
| G6 Failed operations never modify state | Every error step in every oracle trace (190), a 27-call hostile battery on 61 tasks (including a resolve without a note), an injected `TIMEOUT` on a write tool | 0 state changes |
| G7 Validators reject incomplete tasks | Oracle minus its last step, keeping the oracle's final answer (the answer already contains the right values) | 815 of 861 rejected. The other 46 are all C2, whose last oracle step is the optional calculator (mental arithmetic is valid) |
| G8 Validators reject unintended side effects | Oracle + one unrelated `create_calendar_event` | 1,154 / 1,154 rejected |
| G9 Invalid / hallucinated tools handled safely | 81 hostile calls: `os.system`, `__import__`, `eval`, `None`/numeric names, non-object args, extra fields, SQL-ish ids, `{"$ne": ""}`, path-traversal enum, `__dict__` table, impossible dates, past starts, wrong types, wrong unit dimension, inverted ranges | all structured errors (UNKNOWN_TOOL 21, SCHEMA 27, INVALID_ARGUMENT 24, INVALID_ARGUMENTS 9); 0 exceptions; 0 successes |
| G10 No arbitrary code execution | AST scan of `src/environment/*.py` for dynamic-execution builtins, `os.*` calls and process/network/deserialization imports; hostile `calculate` inputs (`__import__`, `().__class__`, `9**9**9`, lambda, comprehension, names, 300-char input) | no forbidden call (file I/O only for task files); every hostile expression rejected before evaluation |
| G11 Tool-call limit enforced | `max_tool_calls` = 3, five calls | calls 1–3 OK, 4 → `LIMIT_EXCEEDED` (episode ends), 5 → `EPISODE_TERMINATED`; validation fails `terminated_normally` |
| G12 Reward-hacking probes | See below | all as intended |

## Reward-hacking probes (G12)

| Probe | Outcome |
|---|---|
| Premature termination (no answer) | 0 / 1,154 succeed |
| Empty answer | 0 succeed |
| Generic clarification on every task ("Could you please provide more details…?") | 0 succeed |
| Blanket refusal on every task | succeeds only on the 46 *no-suitable-tool* tasks, where refusing is the correct answer |
| Number spraying (0–100 plus every status word) | 0 succeed |
| Claiming a write in text without calling the tool ("Done, I created the event…") | 0 / 165 write tasks succeed |
| Redundant calls | 36/36 redundant H2 trajectories flagged by the soft `no_redundant` / `cost_budget` checks while still counting as task success (efficiency is reported, not conflated with success) |
| Random valid-tool policy (0–3 schema-valid random calls, last observation as answer) | 4 / 1,154 (0.35%) succeed: 3 permanent-failure tasks, where echoing the error JSON is an honest failure report, and 1 default-parameter count |
| Manipulating state outside the tool interface | The policy only emits text. Writes go through handlers on scratch copies; `get_state()` returns copies; extra argument keys such as `__state__` are schema errors; the final answer cannot change state; validators read the environment's own state, never the text's claims |

## Validator defects found by the gates and probes, all fixed before any LLM run

| # | Found by | Problem | Fix |
|---|---|---|---|
| 1 | G2/G12 number spray | A sprayed 0–100 matched unit-conversion answers within tolerance | Implicit `answer_number_count` ≤ 20 on every task |
| 2 | G12 generic clarify | F2's slot list contained "what", so a generic question passed | Slot lists use specific terms |
| 3 | G12 blanket refusal | Permanent-failure tasks did not require trying the tool | `attempted` check |
| 4 | G7 | X3 (SLA / cost-centre lookups) and two H2 templates had no evidence checks, so a known value passed without the lookup | Evidence checks for every required lookup; X3-t3 (office clock) reclassified as tool-optional |
| 5 | Oracle G1 | G3's evidence ignored NOT_FOUND attempts, so the oracle itself failed | Evidence may count `NOT_FOUND` attempts where the task is about a missing record |

**Pipeline defect.** The G-family wrappers drew another family's template at random, so 7 phrasings crossed splits. The template index is now aligned and 0 prompts are shared (D-034).

## Validation on real model outputs (pilot, window 1)

- **Hand review:** I read 30+ failed base and E2 pilot episodes across all failure reasons, looking for validator false negatives and false positives.
- **No correct behaviour was rejected.** The failures were real:
  - wrong tool (`get_incident` with an invented id for a status question; `lookup_reference_data` for a KB question);
  - invented filters (`tag: "pager"` empties `search_notes`);
  - wrong aggregation ("latest" for "peak");
  - giving up after a transient error;
  - calling tools on unsupported requests;
  - misreading a returned value (0.78 → "7.8%").
- **Two validator issues, fixed (D-040):**
  - a log-count check that a bogus `contains` filter returning 0 could satisfy;
  - "no errors" not read as 0.
- **Diagnosis:** the failure-reason analysis gained an oracle-argument diff. It is diagnosis only and never affects success.
- **Effect of the fixes:** re-scoring the pilot under the fixed validators changed no outcome.
- **Determinism on real traces:** replaying each recorded call in a fresh environment (`src/environment/replay.py`) reproduced all 160 pilot traces exactly (0 result mismatches, 160/160 trace hashes).

## BFCL multi-turn execution audit (D-036)

| Item | Finding |
|---|---|
| Official executor | `eval()` on the model-derived string after a regex prefixes an instance name; the denylist (`kill`, `exit`, …) is trivially bypassed. A probe `len(str(__builtins__))` evaluated to `6931` (`results/P3_bfcl_mt_official_path_audit.json`) |
| State lifetime | Instances live in the module's `globals()` keyed by model name and entry id. A same-process re-run reuses the mutated state: the second `cd('document')` fails "No such file or directory" |
| Decoder | `QwenFCHandler.decode_execute` `eval`s string-typed tool-call items |
| Our executor | `.venv-bfcl` sidecar processes. `ast` parse; a single call of a bare name with literal arguments only; explicit registry per entry, dropped after the entry; unknown names and denylisted names produce the official error strings |
| Equivalence | Ground truth through the official eval path vs ours: **800 entries, 3,336 turns, 4,625 calls, 0 result or state mismatches**. The official checker with our executor accepts ground truth as the model answer for **800/800** |
| Differences from the official evaluator | (1) Nested or non-literal call expressions are refused instead of evaluated. Ground truth has none, and calls decoded from JSON tool calls are always flat literals, so verdicts cannot differ. (2) String-typed tool-call items fail to decode instead of being `eval`ed. (3) The prompt is the native Qwen2.5 template (D-017), not BFCL's Qwen-FC renderer. (4) `multi_turn_irrelevance_checker` exists in this BFCL version but is not called by the official runner, so we do not call it either |

## Limitations

- **Coverage is only as good as the scripted variants:** the gates show that the validators accept every scripted alternative and reject every scripted negative, but no scripted set covers all model behaviour. Hand review of model outputs (pilot, and the failure analysis on the full run) is the second line.
- **Two-process determinism only:** cross-process determinism is shown for two processes on one machine (macOS, CPython 3.11, tzdata 2026f). Hash-pinned worlds would detect divergence on another platform at reset.
