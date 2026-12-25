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

### 2.1 Run (measured, 2026-12-25)

**Identity and authorisation:**
- **Identity:** `research-user`, now with the least-privilege policy `ToolRoutingKimiK31Invoke` (`bedrock:InvokeModel` on the Kimi K3.1 us inference profile and its foundation models only). The user approved it; it was applied once through the `research-admin` role. Root keys were not used.
- **Budget:** $10 cap.

**Run:**
- **Dev smoke test:** 14 items, all correct, $0.05.
- **Confirm run:** `20261225T174347Z-56167f`.
  - **Requests:** 1,688 / 1,688 successful; no truncation; 0 invalid outputs.
  - **Throttling:** 202 throttled attempts, all recovered.
  - **Latency** (total including retries): P50 601 ms, P95 2.9 s.
  - **Cost:** **$5.31** (estimated at Kimi K3 standard prices; K3.1 is unlisted). Smoke + run = **$5.36 of the $10 cap.**

**Interface:** identical to the local models, as registered:
- **Prompt and parser:** the same R_name prompt (pinned by a unit test against `conditions.render`), and `parse_greedy` + `outcome`.
- **Items:** the same 1,688 items, candidate lists and order.

**Composition:** 1,688 = **1,388 primary composite** (seen 400, unseen tools 500, NO_CALL 400, unseen families 88) **+ 300 hard** (provisional labels). Both are reported separately below.

### 2.2 Results (identical items; multi-seed methods = per-item seed average; paired item bootstrap)

| Method | **Primary 1,388** | Hard 300 | All 1,688 | NO_CALL acc. | Correct-tool acc. | False calls | Missed calls | Wrong tool | Invalid | API failure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base 1.5B | 90.2 | 56.3 | 84.2 | 82.9 | 93.6 | 16.2 | 4.6 | 1.5 | 0.5 | — |
| **SFT 1.5B** (3 seeds: 97.7 / 97.5 / 96.7) | **97.3 ± 0.5** | 76.8 | 93.6 | **96.1** | 97.9 | **3.9** | 1.9 | 0.1 | 0.1 | — |
| GRPO 1.5B (3 seeds) | 94.4 ± 0.6 | 63.6 | 88.9 | 91.9 | 95.6 | 7.9 | 3.1 | 1.1 | 0.2 | — |
| SFT → GRPO | 97.3 | 78.3 | 93.9 | 96.6 | 97.6 | 3.4 | 2.2 | 0.1 | 0.1 | — |
| Frozen Qwen2.5-7B | 94.5 | 70.3 | 90.2 | 95.5 | 94.0 | 4.5 | 5.5 | 0.5 | 0.0 | — |
| **Kimi K3.1** | **97.1** | **90.7** | **96.0** | 92.6 | **99.3** | 7.4 | 0.4 | 0.3 | 0.0 | 0.0 |

**Columns:**
- the rate columns (NO_CALL accuracy to invalid) refer to the primary composite, in %;
- false calls are a share of NO_CALL items; missed calls and wrong tools a share of tool items.

**By track** (seen / unseen tools / NO_CALL track / unseen families):

| Method | Seen | Unseen tools | NO_CALL track | Unseen families |
|---|---:|---:|---:|---:|
| SFT | 98.8 | 97.3 | 98.3 | 85.6 |
| Kimi | 99.8 | 99.2 | 95.0 | 83.0 |
| 7B | 95.8 | 93.0 | 97.8 | 81.8 |

**Paired differences vs Kimi K3.1** (pp, 95% CI; pre-registered wording):

| Comparison | Primary 1,388 | Hard 300 | All 1,688 | NO_CALL track 400 |
|---|---|---|---|---|
| **SFT − Kimi** | **+0.2 [−0.7, +1.1]: non-inferior within 1 pp** | **−13.9 [−18.6, −9.6]: Kimi better** | −2.3 [−3.5, −1.2]: Kimi better | **+3.3 [+1.3, +5.4]: SFT better** |
| SFT per seed (primary) | +0.6 [−0.4, +1.5] / +0.4 [−0.6, +1.2] / −0.4 [−1.5, +0.7] | | | |
| SFT → GRPO − Kimi | +0.1 [−0.9, +1.2]: non-inferior | −12.3 [−17.3, −7.7] | −2.1 [−3.3, −0.9] | +3.8 [+1.8, +6.0] |
| GRPO − Kimi | −2.7 [−3.8, −1.6]: Kimi better (every seed) | −27.1 [−32.4, −22.1] | −7.0 [−8.4, −5.7] | −0.8 [−3.4, +1.7] |
| 7B − Kimi | −2.7 [−3.9, −1.4] | −20.3 [−25.7, −15.3] | −5.8 [−7.3, −4.4] | +2.8 [+0.5, +5.0] |
| Base − Kimi | −6.9 [−8.5, −5.4] | −34.3 [−40.3, −28.7] | −11.8 [−13.6, −10.1] | −10.3 [−14.0, −6.5] |

**Reading:**
1. **Primary composite:** on the pre-registered headline items, the **SFT 1.5B router matches Kimi K3.1** (non-inferior within 1 pp; it is not "outperforms", since the CI includes 0). Each seed is individually within ±1.5 pp.
2. **Error profiles differ:**
   - **SFT:** better on NO_CALL decisions (false-call rate 3.9 vs 7.4%).
   - **Kimi:** better at picking the right tool when one is needed (missed + wrong 0.7% vs 2.0%).
3. **Hard distractors:** Kimi is far better (90.7 vs 76.8%). This is where specialised training on this pool did not reach; hard labels are rule-based and provisional.
4. **GRPO** is below Kimi everywhere except NO_CALL (n.s.). **SFT → GRPO** behaves like SFT.

**Classification:** this is a retrospective paired comparison on an already-analysed split, with one non-deterministic Kimi run. It is not a sealed confirmation.

**Data:** `results/PT_F_comparison.json` (`F1`); bedrock-runtime `results/tool_routing/20261225T174347Z-56167f/summary.json`.
