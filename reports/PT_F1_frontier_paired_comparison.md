# Paper 1 — PT-F1: paired frontier comparison on the Paper 1 confirm split

**Decision:** D-081.

**Status:** §1 is the **registered protocol**, committed before any Kimi K3.1 request on Paper 1 items. §2 holds results.

## 1. Protocol (registered)

**Nature:**
- **Retrospective paired comparison.** The Paper 1 `confirm` split (1,688 items, sha256 `b0f05dbd…`) was already analysed for the local models (freeze r1, D-079).
- **Not a new sealed confirmation.** No gate depends on it.

**Items and interface (identical for every method):**
- **Items:** the 1,688 confirm items, with candidates, descriptions (first 400 characters), order, labels and track tags unchanged.
- **Prompt:** the Paper 1 **R_name** prompt (`routing/conditions.py`: `SYSTEM_NAME` + `_routing_user`), imported by bedrock-runtime (`prompt_mode: R_name`). A unit test pins its equality with `conditions.render`.
- **Parser:** `parse_greedy(text, ex, "R_name")`. **Outcome:** `routing/core.py:outcome`.
- **Primary composite:** 1,388 items (seen 400 + unseen tools 500 + NO_CALL 400 + unseen families 88). Hard (300, provisional) is reported separately.

**Methods and prediction files** (local files verified against `results/PT_R_freeze_r1.json`):

| Method | Seeds / files |
|---|---|
| Qwen2.5-1.5B base | `conf.base` |
| SFT | seeds 42 / 43 / 44: `conf.sftsel`, `conf.s43_500`, `conf.s44_500` (dev-selected checkpoints, D-079) |
| GRPO from base | seeds 42 / 43 / 44: `conf.gC150`, `conf.g43_150`, `conf.g44_150` |
| SFT → GRPO | seed 42: `conf.gD050` |
| Frozen Qwen2.5-7B | `conf7b` |
| **Kimi K3.1** | Bedrock `us.moonshotai.kimi-k3.1`, us-east-1, Converse, `maxTokens` 4,096, no temperature / topP (rejected by the model), default reasoning; **one run** (the model is not deterministic) |

**Analysis** (`paper1-post-training/eval/pt_f_analyze.py`):
- **Metrics per method:** joint accuracy, NO_CALL accuracy, correct-tool accuracy, seen / unseen tools / unseen families / hard, false-call, missed-call, wrong-tool, invalid-output and API-failure rates.
- **Seed averaging:** per-seed values plus mean / SD / min / max for SFT and GRPO.
- **Paired differences (method − Kimi):**
  - on identical items;
  - multi-seed methods use per-item **seed-averaged** correctness;
  - paired item bootstrap 95% CI (4,000, seed 0) plus a sign-flip permutation p;
  - per-seed paired CIs reported separately.
  - Item-level uncertainty and training-seed variability are kept apart; seeds are not treated as test examples.
- **API failures:** counted as wrong (end-to-end). Conditional accuracy is also reported.

**Decision language** (pre-registered):

| Wording | Condition |
|---|---|
| **"outperforms"** | Δ = SFT − Kimi has a 95% CI lower bound > 0 |
| **"non-inferior within 1 pp"** | lower bound > −1 pp |
| **"Kimi better"** | upper bound < 0 |
| **"inconclusive"** | otherwise |

The same wording applies to GRPO, SFT → GRPO and the 7B.

**Cost and authorisation:**
- **Dry-run estimate:** $6.13 for the 1,688 items, at the measured 113 output tokens per request and Kimi K3 standard prices (K3.1 is not in the AWS Price List; re-checked 2026-12-25).
- **Not run without authorisation:** the run is **not executed until the user authorises a budget and a least-privilege identity.** `config_paper1.yaml` ships with `budget_usd: 0`.

## 2. Results

### 2.1 Kimi K3.1: NOT RUN (blocked)

**Identity:**
- **Default identity:** the AWS root user, which this round's instructions forbid.
- **IAM user `research-user`:** lacks `bedrock:InvokeModel` (AccessDenied).
- **`research-admin`:** an administrator role, not least-privilege; not used.

**Budget:** the round's instructions state that the earlier $60 cap does not authorise new work; no new budget has been given.

**What is ready:**
- the protocol (above);
- Paper 1 interface support in bedrock-runtime (commit `4b36c4b`, tests pass);
- `config_paper1.yaml`;
- the dry-run estimate.

**To run:**
1. grant `research-user` (or a dedicated IAM user) `bedrock:InvokeModel` on `arn:aws:bedrock:us-east-1:<account>:inference-profile/us.moonshotai.kimi-k3.1` and the underlying `foundation-model/moonshotai.kimi-k3.1` ARNs in the Regions the profile routes to;
2. set `budget_usd` (≥ $10 recommended for confirm; ≥ $25 with the scale items);
3. run `python -m benchmarks.tool_routing.runner --config benchmarks/tool_routing/config_paper1.yaml --split confirm --yes`;
4. run `pt_f_analyze.py --kimi-confirm <run_dir>`.

### 2.1b Status after the user's approval (2026-12-25)

**Approval:** the user approved the run with a **$10 hard cap**, now set in `config_paper1.yaml`. The dry run gives an estimate of $6.13 for 1,688 requests.

**Identity still missing:** `research-user` still has no `bedrock:InvokeModel`. The least-privilege policy and setup instructions are in bedrock-runtime `docs/iam/` (commit `19d4505`) and await the user's approval / application. Root and admin identities are not used.

**Composition check (1,688 vs 1,388):**
- **Total:** the confirm split has **1,688 items = 1,388 primary + 300 hard**.

  | Track | Items |
  |---|---:|
  | Seen tools | 400 |
  | Unseen tools | 500 |
  | NO_CALL | 400 |
  | Unseen families (44 tool + 44 NO_CALL) | 88 |
  | **Primary composite** | **1,388** |
  | Hard (provisional labels) | 300 |

- **Reporting:** the primary composite is the pre-registered headline metric. Hard items are reported separately. Kimi is run on **all 1,688**, and both subsets are reported.

### 2.2 Local methods on identical items (measured; Kimi column pending)

See §2 of [PT_final_evidence_summary.md](PT_final_evidence_summary.md) and `results/PT_F_comparison.json`.
