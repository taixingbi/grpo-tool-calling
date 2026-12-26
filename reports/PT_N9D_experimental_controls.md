# Paper 1 — N9-D: experimental controls

**Decision:** D-092. **Status:** prepared.

## What is held identical across E1, E1w, E2 and E3 (by construction)

| Control | How it is ensured |
|---|---|
| Starting checkpoint | Pinned base, Qwen2.5-1.5B-Instruct @ 989aa79; fresh LoRA, seed 42 |
| Requests and labels | One input file, `n9_train.inputs.jsonl.gz`; sha256 in `pt_n9_inputs.json` and in each `run_summary.json` |
| Candidate lists and order | The same file; the candidate order inside each prompt is fixed per item |
| Hard-negative exposure | Every arm sees every ND distractor **in its prompt**. Only E2 / E3 add an explicit loss term over them. |
| NO_CALL examples | 1,713 rows, token-identical to N2 / S-HN; SFT term only, weight 1, in every arm |
| Trainable parameters | The same LoRA, identical count: the aux losses add no parameters |
| Optimisation | The same lr, schedule, effective batch 16, 250 steps, the same seeded data order. The micro-batch is chosen once by the preflight and used by every arm. |
| Development data | N9-dev (100 requests × K 20 / 50 / 100 × 3 levels = 900 items); also the N9 validation-loss monitor (128 dev items) |
| Checkpoint selection | Identical rule: the highest N9-dev forced-choice accuracy among steps 124 / 186 / 248, ties → later step. Applied by `pt_n9_analyze.py --select` before any diag output is read. |

## Matched-data and compute-aware comparisons

**Matched data.** E1, E1w, E2 and E3 see exactly the same examples and tokens in context. Any difference is the objective.

**Supervision weight.**
- E2 / E3 add gradient mass on the gold name.
- E1w (tool-item SFT weight 2 = 1 + λ) controls for "more weight on the name" and is the exact τ = 1 listwise equivalent ([PT_N9C](PT_N9C_training_methodology.md)).
- **The registered claim requires E2 > E1w** (fixed-sequence test H2), not only E2 > E1.
- **Caveat:** E1w upweights tool items relative to NO_CALL items, so it can raise call propensity. The primary forced-choice metric is unaffected; for joint routing E1w is compared at matched call rate.

**Compute.** Logged per arm in `run_summary.json`:

| Measure | Logged |
|---|---|
| Training tokens | `tokens_forward` (packed), `supervised_tokens`, `candidate_scoring_tokens` (the extra tokens scored) |
| Optimiser steps | `optimizer_steps` (250) |
| Forward/backward passes | `forward_backward_passes` (micro-batches) |
| GPU-hours | `train_s`, `gpu_hours`, `s_per_step` |
| Peak memory | `gpu_max_alloc_gb`, `gpu_max_reserved_gb` |

**Expected overhead.**

| Arm | Extra tokens vs E1 | Expected wall-time overhead |
|---|---:|---|
| E2 | +2.6% | about +3–5% |
| E3 | +9.6% | about +10–15%, from tokens plus the masked-attention path |

**Registered rule (C6).**
- If E2's measured `train_s` is above 1.25 × E1's, a **compute-matched SFT control** (E1 trained to the same GPU time) is required before any gain can be attributed to the loss.
- For E3 at about 1.10–1.15× no extra control is expected. If one is needed, it goes in the follow-up plan, not the pilot.

## Not attributable to the loss (registered)

- **Supervision:** a gain of E2 over E1 that E1w also achieves (H2 fails) is attributed to extra supervision weight, not to the contrastive loss.
- **Compute:** a gain with E2 compute > 1.25 × E1 is not attributable until the compute-matched control is run.
- **Data:** gains of any N9 arm over E0 (historical SFT, different tool data) are data effects, never loss effects.

## Follow-up controls (only if the pilot passes; separate approval)

Each is listed with the reason it is needed:
1. **3 seeds** for E1, E1w and E2: seed variance; this is the replication gate.
2. **E2 with random negatives** (the same count): does mining matter?
3. **E3 restricted to E2's negatives:** separates "listwise" from "which negatives".
4. **Compute-matched SFT:** needed if C6 triggers.
5. **λ / τ sensitivity, chosen on dev only:** robustness.
6. **Gold position fixed vs randomised:** position bias; trained models showed none in N7-E.
