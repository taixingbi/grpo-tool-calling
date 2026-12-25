# Paper 1 — Experiment comparison (Base vs SFT vs GRPO vs SFT → GRPO)

**Decisions:** D-073 (protocol), D-074 / D-075 (selections, window-2 pre-registration), D-076 (outcome).

| Item | Record |
|---|---|
| Freeze | [`results/PT_protocol_freeze.json`](../results/PT_protocol_freeze.json) (05:30:57 UTC, before any sealed test file was read) |
| Data | [`results/PT_comparison.json`](../results/PT_comparison.json) (aggregates only) |
| Dataset | `pt_bench` v1, test sha256 `cf5cadb7` |

**Analysis:** `paper1-post-training/eval/pt_analyze.py --split test`, run once. It verified every sealed sha256 and the frozen selections.

**Setup:** every arm is Qwen2.5-1.5B-Instruct (LoRA where trained), with the R_name routing prompt (chosen on dev from the frozen base), greedy decoding, the same parser and the same 2,400 test items.

## 1. Main table (test primary composite: seen + unseen + NO_CALL + family, 2,000 items)

| Method | Joint accuracy [95% CI] | NO_CALL | Tool accuracy | Unseen tools | Unseen families | Hard (provisional) |
|---|---|---:|---:|---:|---:|---:|
| Base 1.5B (A) | 85.5 [83.8, 86.9] | 71.1 | 92.9 | 92.0 | 69.5 | 60.8 |
| **SFT (B)** | **95.2** [94.2, 96.1] | 90.8 | **97.5** | **97.7** | 81.2 | **72.0** |
| GRPO from base (C, 150 steps) | 91.1 [89.8, 92.3] | 81.8 | 96.0 | 96.5 | 75.2 | 65.0 |
| SFT + GRPO (D) | 95.1 [94.0, 95.9] | 91.4 | 97.0 | 96.8 | 81.8 | 71.3 |
| *GRPO from base, 300 steps (C-ext, secondary)* | *92.3* [91.1, 93.4] | *85.3* | *96.0* | *96.2* | *76.2* | *65.7* |
| *SFT + GRPO on a filtered pool (D2, secondary)* | *95.2* [94.2, 96.1] | *91.5* | *97.1* | *97.2* | *82.0* | *71.0* |
| Frozen 7B reference | 93.6 [92.5, 94.6] | 89.8 | 95.7 | 95.8 | 79.7 | 68.0 |
| *Base + dev-fitted P(call) threshold (inference only)* | *85.9* | *71.0* | *93.7* | *92.5* | *70.0* | *61.5* |
| *Base with opaque Tool IDs (R_id)* | *71.3* | *46.2* | *84.4* | *83.3* | *67.2* | *54.7* |

**Column definitions:**
- **Tool accuracy:** the correct Tool ID on tool-required items.
- **Unseen tools:** tools never in training nor in any Baseline file.
- **Unseen families:** BFCL / When2Call-test requests.
- **Hard:** lexically competitive distractors (BM25 top-1 equals the gold 19% of the time); labels not human-audited.

**Error breakdown (primary composite, %):**

| Method | False-call rate (NO_CALL items) | Missed-call rate | Wrong-tool rate | Invalid outputs |
|---|---:|---:|---:|---:|
| A | 28.1 | 5.3 | 1.5 | 0.4 |
| B | 8.9 | 2.3 | 0.2 | 0.2 |
| C | 17.3 | 2.5 | 1.1 | 0.5 |
| D | 8.2 | 2.8 | 0.2 | 0.2 |
| 7B | 10.2 | 3.8 | 0.5 | 0.1 |

## 2. Statistics (paired bootstrap 4,000; exact McNemar; Holm across S1–S3)

| Comparison | Δ joint (pp) | 95% CI | Holm p | Pre-registered verdict |
|---|---:|---|---:|---|
| **S1: SFT − base** | **+9.75** | [+8.25, +11.25] | < 1e-6 | **PASS** (invalid 0.15%, NO_CALL 90.8%, tool 97.5%: no collapse) |
| **S2: GRPO − base** | **+5.65** | [+4.55, +6.75] | < 1e-6 | **PASS** |
| **S3: (SFT + GRPO) − SFT** | −0.15 | [−0.50, +0.15] | 0.55 | **FAIL** |
| S4: SFT − base, unseen tools | +5.67 | [+3.50, +8.00] | | PASS |
| S4: SFT − base, unseen families | +11.75 | [+7.50, +16.00] | | PASS |
| S4: GRPO − base, unseen tools | +4.50 | [+2.67, +6.33] | | PASS |
| S4: GRPO − base, unseen families | +5.75 | [+3.25, +8.50] | | PASS |
| S2b (secondary): C-ext − base | +6.85 | [+5.65, +8.10] | | pass |
| S3b (secondary): D2 − SFT | 0.00 | [−0.30, +0.30] | | fail |

**Descriptive (no gate):**

| Comparison | Δ (pp) | 95% CI |
|---|---:|---|
| SFT − frozen 7B | +1.55 | [+0.55, +2.50] |
| (SFT + GRPO) − 7B | +1.40 | [+0.40, +2.35] |
| GRPO − 7B | −2.55 | [−3.80, −1.30] |
| SFT − base calibrated with a threshold | +9.30 | [+7.80, +10.80] |
| GRPO − base calibrated with a threshold | +5.20 | [+4.10, +6.30] |
| SFT − base, hard (provisional) | +11.25 | [+6.75, +16.00] |
| SFT − base, NO_CALL | +18.2 | [+14.8, +21.8] |
| SFT − base, seen tools | +4.6 | [+2.6, +6.8] |

**Dev and test agree:**

| Arm | Dev primary | Test primary |
|---|---:|---:|
| Base | 83.9 | 85.5 |
| SFT | 94.9 | 95.2 |
| GRPO | 90.2 | 91.1 |
| 7B | 94.1 | 93.6 |

## 3. Findings by status

**Confirmed** (pre-registered, test, CI excludes 0):
1. **SFT substantially improves routing** (+9.75 pp). The improvement covers NO_CALL decisions (false calls 28 → 9%), tool choice (+4.6 pp on tool items) and unseen tools (+5.7 pp). It is learning, not prompt formatting: inference-time calibration of the base adds only 0.4 pp. SFT generalizes to unseen request families (+11.75 pp).
2. **GRPO from the base model with only a 0 / 1 verifiable decision reward improves routing** (+5.65 pp) and generalizes (unseen tools +4.5, families +5.75), but less than SFT at this budget.
3. **The SFT-trained 1.5B is more accurate than the frozen 7B** on this benchmark (+1.55 pp). This is descriptive; it was not a gate.

**Negative results:**
1. **GRPO after SFT adds nothing measurable** (S3 fail: −0.15 pp [−0.5, +0.15]).
2. **The pre-registered remedy for zero-variance groups also adds nothing** (S3b: 0.0 pp): offline difficulty filtering, which restored GRPO signal during training.

**Preliminary or pilot:**
- **GRPO budgets:** 150 / 300 steps, one seed.
- **C-ext:** +1.2 pp over C, flattening on dev.
- **Whether a much longer GRPO-from-base run reaches SFT is open.**

**Provisional** (no human labels):
- the hard-track numbers;
- NO_CALL from checked gold removal (200 of 686 test NO_CALL items).

## 4. Experimental deviations and incomplete items

| Item | Detail |
|---|---|
| Window-2 arms | C-ext and D2 were added after window 1 (D-075), on dev and training-log evidence only, before any test output was read. They are reported as secondary, outside the Holm family. |
| Dev shortfalls | dev unseen-tool (161), hard (75) and family (101) are smaller than targeted. Test is complete. |
| Not run | multiple seeds; position robustness of arm D (its adapter sits on the merged SFT model; its test accuracy equals SFT's) |

## 5. Secondary: candidate-order robustness and latency (window 3, descriptive, no gate)

**Data:** [`results/PT_secondary_position_latency.json`](../results/PT_secondary_position_latency.json). Test seen- and unseen-tool items (1,100), each shown with the gold first and with the gold last of the 10 candidates, otherwise identical.

| Arm | Seen: gold first / last | Gap (pp, 95% CI) | Unseen: gold first / last | Gap (pp, 95% CI) |
|---|---|---|---|---|
| Base | 99.2 / 78.2 | **+21.0** [+17.6, +24.6] | 99.5 / 76.7 | **+22.8** [+19.5, +26.2] |
| **SFT** | 98.4 / 99.0 | **−0.6** [−1.6, +0.2] | 97.0 / 97.8 | **−0.8** [−2.2, +0.5] |
| GRPO, 150 steps | 99.0 / 90.8 | +8.2 [+5.8, +11.0] | 98.7 / 91.3 | +7.3 [+5.3, +9.5] |
| GRPO, 300 steps | 98.8 / 93.4 | +5.4 [+3.4, +7.6] | 99.0 / 92.8 | +6.2 [+4.3, +8.2] |

- **The frozen 1.5B keeps a strong last-position bias** even with tool names (about 22 pp).
- **SFT removes it.** Its training candidates were shuffled per example.
- **GRPO reduces it by about two thirds** at 300 steps.

**Single-stream latency** (100 requests, one RTX 3090, vLLM):

| Arm | P50 | P95 | P99 |
|---|---:|---:|---:|
| Base | 77 ms | 98 ms | 111 ms |
| SFT adapter | 85 ms | 109 ms | 122 ms |
| GRPO adapter | 83 ms | 107 ms | 120 ms |

- **LoRA serving overhead:** about 8 ms, because the adapters are unmerged.
- **Merged weights** (as used for arm D) have the base model's cost.
- **Batched throughput:** 71–81 req/s for all arms.

## 6. Reproduce

```bash
python paper1-post-training/data/pt_build.py && python paper1-post-training/data/pt_audit.py
python paper1-post-training/train/pt_make_sft.py
bash scripts/p4g_window_local.sh w1 scripts/gpu/plans/pt_w1.plan 330 scripts/gpu/plans/pt_w1_jobs.txt   # OUT_ROOT=results/pt_runs RUNPREFIX=pt_w1 MODELS="base sftsrv srvC srvD"
bash scripts/p4g_window_local.sh w2 scripts/gpu/plans/pt_w2.plan 200 scripts/gpu/plans/pt_w2_jobs.txt   # MODELS="srvS srvCx srvD2"
python paper1-post-training/eval/pt_analyze.py --freeze
python paper1-post-training/eval/pt_analyze.py --split dev
python paper1-post-training/eval/pt_analyze.py --split test --publish
```
