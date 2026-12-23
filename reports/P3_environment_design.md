# P3 · Executable agent environment: design

**Summary.**
- `src/environment/` is a small, deterministic, stateful tool environment built for one purpose: evaluating, and later training, a tool-calling policy on execution outcomes. It is not a general agent framework.
- **Contents:** 15 allowlisted tools over synthetic fixtures, 31 task families and execution-grounded validators.
- **Interface:** the brief's seven required calls.
- **What it never does:** no tool touches the network, the file system, a subprocess, or `eval`/`exec`.
- **Determinism:** the same task id and seed reproduce the same trace byte for byte, in-process and across processes.

## Architecture

```
task file (public: task_id, prompt | hidden: injections, checks, oracle, failure plan)
        │
        ▼
ToolEnv.reset(task_id, seed) ── build_world(world_seed) + injections ── world hash checked against task file
        │                                     (fresh objects every reset; nothing shared across instances)
        ├─ get_available_tools()  → 15 tool definitions (name, description, JSON Schema). No costs, no validators
        ├─ execute_tool(name, args)
        │     budget → allowlist → JSON object → JSON Schema → defaults → injected failure → handler(scratch copy) → commit
        ├─ get_state()            → deep copy of mutable state + hash (mutating it changes nothing)
        ├─ get_execution_trace()  → every attempted call: args, effective args, status, error, result, cost,
        │                           simulated latency, measured wall-clock, state hash, injected-failure flag
        ├─ terminate(final_answer, reason)
        └─ validate_task()        → execution-grounded checks (hidden spec), state diff, recovery outcome
rollout.run_episode: render (Qwen2.5 chat template) → generate → parse <tool_call> → execute → feed back → …
```

| Module | Role |
|---|---|
| `world.py` | Seeded synthetic fixtures: contacts at RFC 2606 example domains; emails, calendar, notes; 8 services with 6 h of 5-minute metrics and logs; KB articles, incidents, reference tables. `apply_injections` adds task records; `world_hash` pins a world |
| `tools.py` | The registry: 15 `Tool` records (definition, handler, cost, latency, read/write). Handlers raise `ToolError(code, message, field, retryable)` |
| `env.py` | `ToolEnv`, `EnvConfig`, `TaskStore`, `public_view` |
| `safe_math.py` | `calculate` without eval: AST walk with allowlisted nodes and functions, ≤ 200 chars, exponent ≤ 64, \|value\| ≤ 1e15 |
| `timeutil.py` | Time zones from the pinned `tzdata` package (2026f), not the host database; fixed clock |
| `families.py`, `taskgen.py` | 31 task families × 4 templates; grouped splits; pilot and full datasets |
| `validators.py`, `answer.py` | Validation; deterministic analysis of final text (numbers, times, decision type) |
| `policies.py` | Oracle, alternative and known-incorrect scripts, random valid-tool policy, degenerate probes |
| `rollout.py` | Multi-turn LLM episodes; the policy sees only system prompt + user prompt + tool definitions + observations |
| `replay.py` | Re-executes a recorded episode (re-scoring; determinism check on real model traces) |
| `src/rewards/env_reward.py` | Raw reward components for Phase 4 (not used for training) |

## Required interface

| Brief | Implementation |
|---|---|
| `reset(task_id, seed)` | Rebuilds the task's world from its seed and injections and verifies the world hash. It resets budgets, trace and failure plan, and returns only `{task_id, prompt}`. `seed` drives the episode RNG (random failure injection) |
| `get_available_tools()` | The 15 definitions in OpenAI/Qwen function format (D-034: held-out tools stay visible) |
| `execute_tool(name, arguments)` | Returns the result object, or `{"error": {code, message, retryable, field?}}` |
| `get_state()` | Deep copy of `calendar`, `incidents`, `counters` plus `state_sha256` |
| `validate_task()` | See "Validation" below |
| `get_execution_trace()` | Deep copy of the per-call records |
| `terminate(final_answer, reason)` | Ends the episode; later calls return `EPISODE_TERMINATED` and change nothing |
| Isolated instance per rollout | `run_episode` constructs a new `ToolEnv` for each episode; fixtures are rebuilt, never shared (gate G5) |

## Execution semantics

| Concern | Behaviour |
|---|---|
| Tool allowlist | Only names in the registry *and* available for the task. Anything else, including `None`, numbers, `os.system` and padded names, gets `UNKNOWN_TOOL` |
| Argument structure | Non-object arguments → `INVALID_ARGUMENTS` |
| JSON Schema | Draft 2020-12 with `additionalProperties: false` on every tool (D-005 carried over); enums, patterns (ids, dates), ranges. Failures → `SCHEMA_VALIDATION_ERROR` with paths |
| Defaults | Declared defaults are filled in before the handler. The trace keeps both raw and effective arguments |
| Semantic validation | In handlers: real calendar dates; event start in the future; `end_date ≥ start_date`; range ≤ 31 days; unit dimensions must match; incident status transitions (`resolved` is terminal); resolving needs a note; an update must change something; records must exist (`NOT_FOUND`) |
| Write isolation | Handlers run on a deep copy of the mutable state. The copy is committed only if the handler returns. Read-only tools are additionally checked not to have changed anything (defence in depth) |
| Structured errors | `{code, message, retryable, field}`. Codes: `UNKNOWN_TOOL`, `INVALID_ARGUMENTS`, `SCHEMA_VALIDATION_ERROR`, `INVALID_ARGUMENT`, `INVALID_TRANSITION`, `NOT_FOUND`, `TEMPORARY_UNAVAILABLE`, `TIMEOUT`, `PERMANENT_FAILURE`, `LIMIT_EXCEEDED`, `EPISODE_TERMINATED`, `MALFORMED_TOOL_CALL` |
| Failure injection | **Scripted per task** (hidden `failure_plan`): fail call *k* of a tool, or every call (permanent). **Optional random** transient failures at a configured rate, seeded by (task, seed). Injection happens after schema validation, so invalid calls do not consume it |
| Cost / latency | Per-tool simulated cost (0.1 utility … 5.0 `query_metrics`) and latency (5 ms … 900 ms); a `TIMEOUT` is charged `timeout_ms` (5,000). Overridable per tool. Accounted, not slept (`real_sleep` off); measured wall-clock is recorded separately |
| Limits | `max_tool_calls` = 10 attempted calls, rejected and malformed included; the 11th returns `LIMIT_EXCEEDED` and ends the episode. `max_turns` = 8 and `max_prompt_tokens` = 12,000 are enforced by the rollout driver and recorded as the termination reason |
| Malformed model output | Each `<tool_call>` block that cannot be parsed is recorded as `MALFORMED_TOOL_CALL`: it counts as an attempt and is never executed |
| Reproducible traces | `trace_digest()` hashes the trace without wall-clock fields. Equal across repeated runs, fresh processes with a different `PYTHONHASHSEED`, and replays of recorded LLM episodes |

## Tools

| Tool | Domain | R/W | Required args | Optional args | Defaults | Cost | Latency ms |
|---|---|---|---|---|---|---|---|
| `search_email` | personal | read | — | query, sender, after, before, limit | limit 10 | 1.0 | 120 |
| `get_email` | personal | read | email_id | — | — | 1.0 | 80 |
| `search_calendar` | personal | read | start_date, end_date | query | — | 1.0 | 100 |
| `create_calendar_event` | personal | **write** | title, start | duration_minutes, timezone, attendees, location | duration 30, timezone America/New_York | 2.0 | 250 |
| `search_notes` | personal | read | query | tag | — | 1.0 | 90 |
| `get_service_status` | enterprise | read | service_id | — | — | 1.0 | 100 |
| `query_metrics` | enterprise | read | service_id, metric | window_minutes, aggregation | 60, avg | 5.0 | 900 |
| `query_logs` | enterprise | read | service_id | min_level, window_minutes, contains, limit | ERROR, 60, 20 | 3.0 | 600 |
| `search_knowledge_base` | enterprise | read | query | limit | 5 | 2.0 | 300 |
| `get_incident` | enterprise | read | incident_id | — | — | 1.0 | 80 |
| `update_incident` | enterprise | **write** | incident_id | status, severity, assignee, note | — | 2.0 | 250 |
| `calculate` | utility | read | expression | — | — | 0.1 | 5 |
| `convert_units` | utility | read | value, from_unit, to_unit | — | — | 0.1 | 5 |
| `convert_timezone` | utility | read | datetime, from_timezone, to_timezone | — | — | 0.1 | 5 |
| `lookup_reference_data` | utility | read | table | key | — | 0.5 | 50 |

- **Similar-tool pairs on purpose:**
  - `search_notes` vs `search_knowledge_base` (same topics, different facts);
  - `query_metrics` vs `query_logs`;
  - `search_calendar` vs `create_calendar_event`;
  - `get_service_status` (cheap) vs metrics and logs (expensive).
- **Defaults are stated in the descriptions** ("Defaults to 30"), which the default-parameter families test.

## Synthetic world

- **Fixed clock:** Wednesday 2026-03-11 09:00, America/New_York. US daylight saving began on Mar 8, Europe's begins on Mar 29, so London is 4 h ahead of New York until Mar 29 and 5 h after. This is a deliberate time-zone trap.
- **People:** generated from first and last name lists at `example.com/.org/.net`. The user is "Alex Morgan" (`alex.morgan@example.com`).
- **Entirely synthetic:** services, incidents, KB articles, offices, cost centres and the "currency reference rates" table. Nothing is real personal or enterprise data, and nothing is fetched at runtime.

## Validation

See D-035 and `src/environment/validators.py`.

- **Read-only tasks:**
  - the correct information appears in the final answer (numbers with tolerances, normalized text, clock times in any common format);
  - known wrong values are absent (distractors computed from the plausible wrong paths);
  - the required evidence was actually retrieved by a successful call with the right key arguments.
- **Write tasks:**
  - exactly the expected state change (target entity, fields, constraints such as title, start instant in UTC, duration, attendees, required note);
  - every other difference between initial and final state fails `no_unintended_changes`.
- **No-tool tasks are told apart by type:**
  - direct answer (correct content, no calls);
  - no suitable tool (inability stated, no calls, no claimed success);
  - clarification (asks about the missing slot, no write);
  - incorrect refusal and unnecessary invocation are failure reasons in the analysis.
- **Failure-recovery tasks** separate transient errors (`retryable: true`; success needs a later successful call and a correct answer) from permanent ones (success needs attempting the tool, at most 3 tries, acknowledging the failure, and no invented numbers).
- **Alternative paths pass:**
  - creating the event in its own zone vs converting first;
  - mental arithmetic vs `calculate`;
  - calendar vs invitation email;
  - one range search vs day-by-day.
- **Soft constraints** (cost budget, no redundant calls) are reported separately and do not affect `success`.

## Things the environment deliberately does not do

- **Not a general agent framework:** no planner, memory, MCP or plugin system.
- **No real side effects:** writes live only in the episode's state.
- **No hidden information reaches the policy:** checks, oracle trajectories, failure plans and costs never appear in prompts. `public_messages_ok` and the dataset tests check this.
- **No dynamic code:** an AST scan of `src/environment/` (gate G10) finds no `eval`/`exec`/`compile`/`__import__`/`getattr`, no `os.*` calls, and no process, network or pickle imports. File I/O is limited to reading and writing task files.
