# Paper 1 (post-training) — frozen evaluation protocol (PT-B, D-073)

**Written before any training run and before any Paper 1 model output exists.**

| Item | Record |
|---|---|
| Dataset freeze | [`data/manifests/derived/pt_bench.json`](../data/manifests/derived/pt_bench.json) |
| Training-input freeze | [`data/manifests/derived/pt_train_inputs.json`](../data/manifests/derived/pt_train_inputs.json) |
| Audit | [PT_dataset_audit.md](PT_dataset_audit.md) |

## 1. Task, model and arms

**Task:** request + candidate tools (Tool ID, name, description; K = 10 in evaluation) → exactly `NO_CALL` or one candidate Tool ID.

**Model:** Qwen2.5-1.5B-Instruct @ 989aa79. Every arm uses the same prompt, output format, parser (Baseline `routing/conditions.py`), greedy decoding (temperature 0, max 32 new tokens) and evaluation code ([`pt_eval.py`](../paper1-post-training/eval/pt_eval.py)).

| Arm | Start | Training | Config (sha256 in the freeze record) |
|---|---|---|---|
| A | base | none | — |
| B | base | LoRA SFT, 500 steps × 16 (8,000 rows, 1 epoch); checkpoints at 125 / 250 / 375 / 500 | `configs/pt_sft.yaml` |
| C | base | GRPO pilot, 150 steps × 8 prompts × G = 8 (9,600 rollouts); checkpoints at 50 / 100 / 150 | `configs/pt_grpo.yaml` |
| D | selected B checkpoint (merged) | the same GRPO pilot | `configs/pt_grpo.yaml` |

**GRPO reward:**
- 1 for a correct decision (correct NO_CALL or correct Tool ID);
- 0 otherwise (wrong tool, unnecessary call, missed call, invalid output);
- no other terms.

The reward is fixed now and is not changed after seeing any result.

**References (no gate):**
- the frozen Qwen2.5-7B-Instruct on the same items and prompt;
- frozen-base inference-time methods: constrained decoding and a dev-fitted P(call) threshold, as in the Baseline.

The question "does training beat the best prompt-only method?" is answered against these.

## 2. Representation (chosen on dev from the frozen base only)

**Candidates:**
- `R_id`: the routing prompt with opaque random Tool IDs; the model writes the ID;
- `R_name`: the same prompt with tool names as identifiers; the model writes the name, which is mapped back to its Tool ID.

Scoring is always on the Tool ID.

**Rule:** the representation with the higher frozen-base dev joint accuracy (greedy) is used for **all** arms, both for training data and for evaluation; a tie goes to `R_id`. It is applied automatically inside the GPU window before training ([`pt_select.py`](../paper1-post-training/eval/pt_select.py)).

**Why both arms of the comparison use one representation:** any training gain must be measured with the representation held fixed, so it cannot come from switching to semantic IDs.

## 3. Data

| Split | Items | Use |
|---|---:|---|
| train_sft | 8,000 | SFT |
| train_grpo | 3,000 (disjoint rows) | GRPO prompts |
| dev | 837 | representation choice, checkpoint selection, threshold fitting; never a final result |
| **test** | **2,400** | **confirmatory; outputs sealed when collected; analysed once after the freeze file exists** |

**Training composition:** seen tools only, as gold and as distractors; 45% standard, 15% similar distractors, 25% dataset NO_CALL, 15% checked gold-removed NO_CALL; K ∈ {5, 10, 15, 20}, shuffled order.

**Test tracks:**

| Track | Items | Contents |
|---|---:|---|
| `seen_tool` | 500 | gold tool appears in training |
| `unseen_tool` | 600 | reserved-group tools never seen in training nor in any Baseline file; 184 have a functional alias among the training tools, reported separately |
| `nocall` | 500 | 300 dataset irrelevance + 200 checked gold removal |
| `family` | 400 | BFCL / When2Call-test requests, a request family absent from training |
| `hard` | 400 | lexically competitive distractors; BM25 top-1 equals the gold only 19% of the time; **labels provisional** |

## 4. Metrics

**Primary endpoint:** joint routing accuracy on the **test primary composite**: seen_tool + unseen_tool + nocall + family, 2,000 items.

**Also reported per track:**
- joint accuracy;
- correct-tool accuracy (tool items);
- NO_CALL accuracy;
- false-call rate (calls on NO_CALL items);
- missed-call rate;
- wrong-tool rate;
- invalid-output rate;
- unseen-tool and unseen-family accuracy.

**Secondary:**
- hard-distractor accuracy (provisional);
- unseen-tool accuracy without functional aliases;
- training cost (tokens, optimizer steps, rollouts, GPU time, peak memory);
- inference latency and throughput.

**Candidate-order robustness:** every item already has a random order, and position is reported for the selected arms only if time allows. It is not a gate.

## 5. Selection rules (dev only)

| Stage | Rule |
|---|---|
| SFT checkpoint | highest dev joint accuracy (all 837 dev items); tie → earliest |
| GRPO checkpoints (C and D separately) | the same rule |
| Base inference-time references | P(call) threshold fitted on dev |

Test outputs are collected for the selected checkpoints only (plus base, both representations, and the 7B).

## 6. Success criteria (pre-registered)

Paired on the test primary composite:

| ID | Question | Criterion |
|---|---|---|
| **S1 (SFT)** | Does SFT improve routing? | B − A ≥ +5 pp joint, paired 95% CI lower bound > 0; B invalid-output rate ≤ 2%; no collapse (B NO_CALL accuracy ≥ 50% and B correct-tool accuracy ≥ 50%) |
| **S2 (GRPO from base)** | Does GRPO improve routing? | C − A > 0, CI lower bound > 0 |
| **S3 (SFT → GRPO)** | Does GRPO add to SFT? | D − B > 0, CI lower bound > 0 |
| **S4 (generalization)** | Does training preserve unseen-tool and unseen-family routing? | for each trained arm that passes its S-criterion, on `unseen_tool` and on `family` separately: arm − A CI lower bound > −3 pp |

**Descriptive only (no gate):**
- best arm vs the frozen 7B, with a non-inferiority margin of 2 pp;
- trained arms vs the best frozen-base inference-time method, to isolate learning from calibration.

**Statistics:**
- paired bootstrap, 4,000 resamples, 95% percentile CIs (one cluster per item; items are distinct requests);
- exact McNemar as secondary;
- Wilson CIs for single proportions;
- Holm correction across the three superiority tests S1–S3.

GRPO arms C and D are **pilots** (150 steps). A failed S2 / S3 means "not shown at this budget", not "GRPO does not work".

## 7. Integrity

- **Sealing:** test outputs are sealed by sha256 when they are collected (`results/pt_runs/w1/sealed/SEALED.json`).
- **Freeze before analysis:** after the window, the dev selections and this protocol are frozen in `results/PT_protocol_freeze.json` before `pt_analyze.py --split test` may read the sealed files.
- **No tuning on test:** nothing is tuned on test, and the reward, configs and selection rules are not changed after any test result.
