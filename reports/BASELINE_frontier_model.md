# Baseline — Frontier-model routing baseline (Kimi K3.1 on Amazon Bedrock)

**Decision record:** D-080.

**Status:** §1–§3 are frozen before the full benchmark run. §4 onward holds the measured results.

**Classification:** an **additional descriptive baseline comparison** on the already-inspected P1-B confirm benchmark. It is **not** a new independent confirmation.

## 1. Repository verification (canonical Bedrock repository)

| Check | Result |
|---|---|
| GitHub API (unauthenticated) for `taixingbi/bedrock-runtime` and `taixingbi/benchmark-bedrock` | both "Not Found": private repositories; repository IDs not readable without authentication |
| `git ls-remote` on both URLs | **not completed:** the git credential helper (macOS keychain) did not answer during this session (see the Progress note) |
| Local checkouts | exactly one: `model-serving/bedrock-runtime`, `origin = https://github.com/taixingbi/bedrock-runtime.git`, branch `main`; HEAD `530f253` before this work |
| No `benchmark-bedrock` checkout | none exists locally; nothing was cloned or duplicated |

**Conclusion:**
- `bedrock-runtime` is the canonical repository; it holds the runtime and the existing quality and performance benchmarks.
- The user's observation of a shared repository ID is consistent with `benchmark-bedrock` having been renamed.
- No remote was changed, because the local remote already uses the canonical name.

**Reused components:**
- `bedrock_runtime/converse()`: Converse API, typed errors, retries with jittered backoff, usage, latency;
- `benchmarks/common.py`: fsynced JSONL, run ids, percentiles;
- the offline-test pattern with a fake client.

**New module:** `benchmarks/tool_routing/` (commit `7229a22`). The existing MMLU-Pro / GPQA Diamond / IFEval quality and performance benchmarks are unchanged; their tests pass (89 tests total).

**Runtime change:** `converse()` now also records `cacheReadInputTokens` / `cacheWriteInputTokens`. Bedrock applies automatic prompt caching to this model and reports cache tokens **outside** `inputTokens`; without the fix, input usage was undercounted about 15–20×.

## 2. Model selection (frozen before any confirm-split request)

**Candidates checked in us-east-1** (Bedrock `ListFoundationModels`, `ListInferenceProfiles`, one trivial "Reply with exactly: OK" call each; no benchmark item was used):

| Model | Listed | Invocation |
|---|---|---|
| **Moonshot AI Kimi K3.1** (`moonshotai.kimi-k3.1`, profile `us.moonshotai.kimi-k3.1`) | ACTIVE, inference profile | **OK**: 0.53 s, reasoning content returned; `temperature` and `topP` rejected (ValidationException) |
| Anthropic Claude Fable 5.2 (`us.anthropic.claude-fable-5-2`) | ACTIVE | **AccessDenied** ("not available for this account") |
| Anthropic Claude Opus 5.6 (`us.anthropic.claude-opus-5-6`) | ACTIVE | **AccessDenied** |

**Selected: Kimi K3.1.**
- **Why:** it is the user's preferred candidate, the newest Moonshot model on Bedrock (K3.1 > K3 > K2.5), and among the strongest general-purpose models this account can invoke.
- **Not usable:** the stronger-or-comparable Anthropic models are not accessible to this account.
- **Choice made before any benchmark result** and not revisited.
- **One model only:** only one frontier model is benchmarked; no model was compared to pick the most accurate.

**Not verified here:** the provider's published capability claims (tool use, instruction following). No other frontier model was evaluated.

**Quota:** cross-Region inference, 1,000,000 tokens per minute, adjustable (Service Quotas `L-B37A8021`).

**Price** (AWS Price List API, 2026-12-25):
- **K3.1 is not listed.** Planning and reporting use **Kimi K3 on-demand standard, us-east-1**.
- **Per million tokens:** input $3.30, cache write (30 min) $4.125, cache read $0.33, output $16.50.
- **Reported costs are estimates at that price, not invoice amounts.**

## 3. Frozen evaluation configuration

| Item | Value |
|---|---|
| Benchmark | P1-B confirm, `data/processed/paper1/bench/confirm.jsonl`, sha256 `46803f49…`, 5,600 items: seen 1,000 / unseen tools 1,000 / hard 600 / unseen families 1,500 (core 4,100) + scale 1,500 (K = 5, 10, 20, 50, 100; 300 each) |
| Prompt | the original zero-shot routing prompt, `routing/llm.py` `messages(ex, "zero")` (system prompt + "Available tools: - Tool ID: name - description … Answer with one Tool ID from the list or NO_CALL."), imported, not copied; the frozen 7B / 1.5B zero-shot rows used the same prompt |
| Scorer | `routing/core.py` `parse_output` / `outcome`: strict, unchanged; invalid outputs and API failures count as wrong (end-to-end) |
| Model call | Converse, `us.moonshotai.kimi-k3.1`, us-east-1, `maxTokens` 4,096, no temperature / topP (rejected by the model), default reasoning, no tools / tool config |
| Execution | concurrency 4, 120 requests / min, up to 6 attempts (backoff 2–60 s with jitter), read timeout 300 s |
| Budget | **hard cap $60.** Estimate from the dev smoke test: about $25–30 |
| Code / config sha256 | `config.yaml` `c49fcafe…`, `runner.py` `c27a824c…`, `dataset.py` `2856e1f7…`, `report.py` `df4713a6…`, `bedrock_runtime/client.py` `6c72babd…` (bedrock-runtime commit `7229a22`) |

**Preflight:**
- **AWS authentication:** the default credential chain (the root user of the personal research account, which the bedrock-runtime README advises against).
- **Invocation access:** verified.
- **Offline tests:** 89 passed.
- **Dry run:** passed; checksums verified.
- **Smoke tests:** two runs on 40 track-stratified **dev** items (not confirm), 40 / 40 successful, P50 611–696 ms, about $0.002 per request.
  - **Non-determinism:** the same 40 items scored 92.5% and 95.0% in the two runs.
  - **Cost accounting:** the first run's cost undercounted cache tokens; this was fixed before freezing.

## 4. Results

*Filled after the run.*
