# Paper 1 — PT-R1: replication protocol

**Decision:** D-078. Written and committed before any replication training.

**Status:** this document is the plan. Every result is reported in the PT-R2 to PT-R7 reports. Anything not marked as measured there was not run.

**Scope:** unchanged. The task is single-decision tool routing: a request plus candidate tool names and descriptions go in, and either NO_CALL or one Tool ID comes out. Arguments, tool execution, final answers and online learning are out of scope. Paper 2 is not started.

## 1. Integrity of the first cycle (verified, `results/PT_R1_integrity.json`)

The check is `paper1-post-training/eval/pt_r1_verify.py`.

| Check | Result |
|---|---|
| Frozen splits (train_sft, train_grpo, dev, test) and R_name training inputs, on the workstation | sha256 equal to `pt_bench.json`, `pt_train_inputs.json` and `PT_protocol_freeze.json` |
| The same training inputs on gpu-node-1 | equal |
| Frozen splits rebuilt from scratch by `pt_build_confirm.py` | byte-identical (all four sha256 equal) |
| 9 sealed test output files (7 × 1.5B, 2 × 7B) | unchanged |
| 18 served checkpoints (SFT, GRPO-C / C-ext, GRPO-D / D2, merged SFT) on gpu-node-1 | sha256 equal to the hashes recorded at serving time |
| `pt_analyze.py --split test` re-run | output identical to the published `results/PT_comparison.json` (deterministic bootstrap) |

**What is preserved:**
- the original test results;
- the freeze (`results/PT_protocol_freeze.json`);
- the frozen code at commit `9a9cb3d`.

**What is new:**
- `pt_eval.py`: `--tokenizer`, the confirm split and de-duplicated model lists.
- The trainers (`grpo_routing.py`, `src/training/sft_train.py`): `--seed`, `--model`, `--revision`, `--eot`, `--batch` and a numeric resume sort.
- `merge_lora.py` and `serve_lora.sh`: a Granite option.
- Defaults are unchanged and the frozen seed-42 runs are not re-run.
- **LoRA initialisation:** with `--seed`, the GRPO trainer seeds the LoRA-A initialisation. The original seed-42 GRPO run used torch's default generator state; it was deterministic, but not controlled by the config seed.

### 1.1 Status of the opened test split
- `test` (2,400) was analysed once (D-076).
- In this session it is used only for:
  1. **regression:** re-evaluation of the frozen seed-42 arms (base, SFT, GRPO-C), to check that serving reproduces the sealed outputs;
  2. **replication:** the new seeds under the frozen protocol, reported next to seed 42;
  3. **descriptive learning curves:** fixed checkpoint lists, never used for selection.
- No hyperparameter or checkpoint is chosen on test.

### 1.2 Fresh confirmation split `confirm` (sealed)
- Built by `paper1-post-training/data/pt_build_confirm.py`: seed 41002, sha256 `b0f05dbd…`, 1,688 items.
- **Pipeline:** the frozen `pt_build.py` is rebuilt in memory and its outputs are verified identical, so `confirm` consists exactly of the rows that pipeline left unused.
- **Exclusions:**
  - any pid, skeleton or exact text of train, dev or test;
  - any word-trigram near duplicate (≥ 0.6) of a train, dev or test request.

| Track | Items | Source rows |
|---|---:|---|
| seen_tool | 400 | 305 reserved + 95 training-region rows never trained on |
| unseen_tool | 500 | reserved; tools never trained and not exposed in the Baseline; 157 tagged as functional aliases |
| nocall | 400 | 240 dataset irrelevance (239 from training-region rows never trained on) + 160 checked gold removal |
| family | 88 | reserved (BFCL / When2Call test); **shortfall 162**: no more unused family rows exist |
| hard | 300 | 150 reserved unseen + 150 training-region seen; **provisional** labels |

- **Primary composite on confirm:** 1,388 items (seen + unseen + NO_CALL + family).
- **Source region:** the reserved region did not hold enough unused seen-tool and irrelevance rows. Those came from training-region rows that were never in `train_sft` / `train_grpo`, under the same exclusions. They are recorded per item, and confirm results are also reported on the reserved rows alone.
- **Sealing:** outputs on `confirm` are sealed at collection (sha256 in `sealed/SEALED.json`). They are analysed only after the freeze file of that model family exists (§6). Intermediate checkpoints are never evaluated on `confirm`.

### 1.3 Human annotation
- **No human annotation exists.** The hard track and the gold-removed NO_CALL items stay **provisional**.
- An annotation packet (identifiers and instructions only; no labels) is prepared under `paper1-post-training/annotation/`.

## 2. Arms (Qwen2.5-1.5B-Instruct @ 989aa79; R_name prompt; greedy decoding; frozen parser)

| Arm | Recipe | Seeds | Status before this session |
|---|---|---|---|
| A base | frozen | — | done |
| B SFT | `pt_sft.yaml` unchanged (LoRA r16 / α32, lr 1e-4 cosine, eff. batch 16, 500 steps) | 42 (existing), 43, 44 | 42 done |
| C GRPO from base | `pt_grpo.yaml` unchanged (lr 1e-5, G = 8, 8 prompts / step, 150 steps, β 0.04, clip 0.2) | 42 (existing), 43, 44 | 42 done |
| D SFT → GRPO | `pt_grpo.yaml` from the merged seed-42 SFT | 42 only (more seeds only if time remains: not planned) | done |
| C-ext | GRPO-C seed 42 continued (PT-R4) | 42 | 300 steps done |
| SFT-P1200 / SFT-P2400 | `pt_sft.yaml`, one epoch on exactly the 1,200 / 2,400 GRPO-pool prompts GRPO-C seed 42 drew in steps 1–150 / 1–300 (same rendered prompts, gold completions; 75 / 150 optimizer steps, cosine over the run) | 42 | new |

- **Seeds** change only `--seed`. For SFT that covers the HF seed, data order and LoRA init; for GRPO it covers prompt order, rollout sampling and LoRA init.
- **Fixed across seeds:** everything else, including data, prompt, candidate order, parser and selection rule.

**Selection (dev only, rule of D-073):**
- the highest dev joint accuracy over all 837 dev items;
- ties go to the earliest checkpoint;
- SFT candidates are 125 / 250 / 375 / 500;
- GRPO candidates are 50 / 100 / 150.

**Exposure-matched SFT:** these runs use their final checkpoint, fixed in advance (equal exposure is the point of the arm).

## 3. Second model family (PT-R5)

**Model selection:**

| Model | Status |
|---|---|
| Llama 3.2 3B Instruct (preferred) | gated; this account has no access (HTTP 401); no mirror is used to bypass the licence gate |
| **IBM Granite 3.1 2B Instruct** (revision `bbc2aed5`) | **selected** |

**Why Granite:** the choice was made before any evaluation, on access and compute only:
- Apache-2.0 and ungated;
- a model lineage independent of Qwen;
- 2.5B parameters, close to the 1.5B Qwen, so it fits the RTX 3090 budget;
- vLLM 0.17.1 LoRA support (`GraniteForCausalLM` implements `SupportsLoRA`);
- the chat template is deterministic when a system message is given (no date injection).

**Interface:**
- the same R_name routing prompt (no representation search) rendered with Granite's chat template;
- completion `<identifier><|end_of_text|>`;
- the same items, parser, reward and selection rule.

**Arms:**
- **M0:** frozen Granite.
- **M1:** SFT, with `pt_sft.yaml` unchanged. If the 10-step sanity run peaks above 22.5 GB reserved, the per-device batch becomes 2 × accumulation 8, with the same effective batch of 16.
- **M2:** GRPO from base, with `pt_grpo.yaml` unchanged.
- **M3:** SFT → GRPO, only if the measured time allows. Otherwise it is reported as not run.

**Seeds:** one seed (42) per Granite arm, stated as a limitation.

## 4. Longer GRPO (PT-R4): pre-registered rule

**Resume is compatible:**
- constant learning rate, so there is no scheduler state;
- AdamW state is saved in every checkpoint;
- the RNG is re-seeded every step (`seed * 1000 + step`);
- the prompt order is a fixed function of the seed;
- the config is unchanged.

**Steps:** C-ext (seed 42) resumes from step 300 to step 400 and is evaluated on dev at 350 and 400.

**Continue to 500 only if both hold:**
1. dev(400) − dev(300) ≥ +0.5 pp;
2. stability over steps 301–400:
   - valid-output rate ≥ 0.98;
   - NO_CALL output rate in [0.15, 0.85];
   - no non-finite loss or gradient;
   - mean KL per token ≤ 0.05.

**Otherwise:**
- record a plateau;
- redirect the remaining compute to replication / Granite.

**Cap:** 500 steps in this session; no 750 / 1,000 run without new evidence.

**Confirm evaluation:** at most one C-ext checkpoint, the dev-selected one among 300 / 350 / 400 (/ 450 / 500).

## 5. Pre-registered comparisons

**Primary metric:** joint accuracy on the primary composite (confirm: 1,388 items).

**Confirmatory family on `confirm` (Qwen; Holm over Q1–Q5):**

| ID | Comparison | Claim if it passes |
|---|---|---|
| Q1 | SFT (mean of 3 seeds) − base | SFT improves routing |
| Q2 | GRPO-C (mean of 3 seeds) − base | GRPO from base improves routing |
| Q3 | SFT (3-seed mean) − GRPO-C (3-seed mean) | SFT outperforms GRPO at the frozen budgets |
| Q4 | **compute-matched:** SFT step 500 (3-seed mean; ≈ 21 min GPU) − GRPO-C step 100 (3-seed mean; ≈ 24 min GPU **including rollout generation**, so GRPO gets ≥ SFT's GPU time) | the SFT advantage holds at matched compute |
| Q5 | **exposure-matched:** SFT-P1200 − GRPO-C seed 42 step 150 (the same 1,200 prompts) | the SFT advantage holds at equal prompt exposure |
| Q6 | **equivalence:** D (seed 42) − SFT (seed 42), margin ±1.0 pp, TOST at α = 0.05 (the 90% paired bootstrap CI must lie inside [−1, +1]) | GRPO after SFT changes joint accuracy by less than 1 pp; outside the Holm family |

**Statistics:**
- **Seed averaging:** each arm's per-item score is the seed-averaged correctness (0, ⅓, ⅔, 1).
- **Bootstrap:** paired item bootstrap (4,000 resamples, seed 0) gives the 95% CI. This is **evaluation uncertainty conditional on these seeds**.
- **p-values:** a paired sign-flip permutation test (20,000) on per-item differences. Holm is applied over Q1–Q5, and a comparison passes if the Holm p < 0.05 and the CI excludes 0.
- **Seed variability** is reported separately: per-seed accuracy, mean, SD, min and max, plus the per-seed paired CI for each seed. "Consistently" means that **every** seed's own paired CI excludes 0 in the stated direction.
- Seeds are never treated as independent test sets.
- A non-significant difference is reported as inconclusive, not as equivalence; only Q6 tests equivalence.

**Granite on `confirm` (separate Holm family, G1–G3):**
- G1: M1 − M0.
- G2: M2 − M0.
- G3: M1 − M2.
- M3 − M1 is descriptive.

**Replication on the opened test (descriptive, labelled replication):**
- S1–S3 recomputed for every seed;
- unseen-tool accuracy with and without functional aliases;
- results by NO_CALL provenance;
- results on the hard track.

**Secondary, descriptive:**
- arm-D position robustness (merged SFT + GRPO-D adapter, gold first vs last);
- reward-signal probes (§7);
- accuracy against GPU hours, optimizer steps and training tokens.

## 6. Freezes

`paper1-post-training/eval/pt_r_analyze.py --freeze qwen|granite` writes `results/PT_R_freeze_<family>.json`:
- all selections;
- the sealed sha256 of every `confirm` / `test` output;
- the sha256 of this protocol and of the analysis code.

It is written before any new confirm or test output of that family is read, and the analysis refuses to run without it.

## 7. Reward-signal analysis (PT-R6)

`pt_reward_probe.py` serves a checkpoint and draws n = 8 samples at T = 1 (the GRPO rollout distribution) for every GRPO-pool prompt and every dev item, scored with the unchanged reward.

**Checkpoints probed:** base, SFT seed 42, GRPO-C at 50 / 150 / 300, D at step 50, D2 at step 50 and the new SFT seeds.

**Measures:**
- the share of all-correct, all-wrong and mixed groups;
- reward variance by track, candidate-set size, label, checkpoint and hard distractors;
- the existing train logs of C, D and D2.

No reward change and no new training method.

## 8. GPU plan (gpu-node-1 only; gpu-node-2 is never contacted)

| Window | Content | Estimated GPU time |
|---|---|---|
| R1 | regression, confirm and probes for the frozen arms; SFT seeds 43 / 44; GRPO-C seeds 43 / 44; SFT-P1200 / P2400 | ≈ 2.8 h (measured: SFT 21 min, GRPO-C 150 steps 36 min) |
| R2 | Granite M0 / M1 / M2 (with 10-step sanity runs); C-ext 300 → 400 (→ 500 by rule); M3 if time allows | ≈ 2.5–3 h (estimate: Granite ≈ 1.7× Qwen compute) |

**Memory risk:** the frozen Qwen SFT recipe peaked at 23.9 GB reserved on the empty GPU and is run unchanged; it completed before. Granite uses the sanity-run gate of §3.

**Window procedure** (`scripts/p4g_window_local.sh` → `p2_window.sh`):
- read-only preflight;
- plan checksum and required files verified on the node;
- the shared 7B vLLM is stopped only inside the window;
- the EXIT trap restores it and verifies health, `/v1/models` and a test inference;
- a watchdog is armed;
- each job logs GPU memory, utilisation and temperature;
- downtime is recorded.
