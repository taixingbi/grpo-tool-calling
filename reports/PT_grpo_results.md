# Paper 1 — GRPO results (PT-E: arms C, D and the window-2 arms C-ext, D2)

**Decisions:** D-073 (pre-registration), D-074 (window 1), D-075 (window-2 pre-registration), D-076 (outcome).

| Item | Record |
|---|---|
| Trainer | [`grpo_routing.py`](../paper1-post-training/train/grpo_routing.py) |
| Config | [`pt_grpo.yaml`](../paper1-post-training/configs/pt_grpo.yaml) |
| Prompts | train_grpo (3,000 prompts, sha256 `852b4fb1…`, R_name) |
| Data | `pt_bench` v1 |

**Reproduce:**
- **Window 1:** `scripts/gpu/plans/pt_w1.plan`, jobs `pt_w1_grpoC` and `pt_w1_grpoD`.
- **Window 2:** `scripts/gpu/plans/pt_w2.plan`, jobs `pt_w2_grpoCx` (resume) and `pt_w2_grpoD2`, plus `paper1-post-training/train/pt_filter_pool.py`.

## 1. Method

- **Task and sampling:** single-turn routing; 8 prompts × G = 8 samples per step (T = 1, top-p 1, top-k off).
- **Reward:**
  - 1 for a correct decision (correct NO_CALL and correct Tool ID weighted equally);
  - 0 otherwise, invalid outputs included;
  - no other terms; never changed.
- **Objective:**
  - advantage = reward − group mean;
  - clipped objective (ε = 0.2) with k3 KL (β = 0.04) to the starting checkpoint;
  - LoRA r = 16, lr 1e-5, gradient clip 1.0;
  - one on-policy pass per batch.

## 2. Training (actual budgets)

| Arm | Start | Steps | Rollouts | Tokens processed | Wall time | Peak GPU | Reward (first 10 → last 10 steps) | Zero-variance groups (of 8) | KL / token (last 10) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| C | base | 150 | 9,600 | 3.66 M | 2,188 s | 22.2 GB | 0.75 → 0.87 | 5.7 → 6.8 | 0.062 |
| C-ext (resumed C) | base | 300 | 19,200 | 7.27 M | 4,362 s | 22.2 GB | → 0.93 | → 7.4 | 0.031 |
| D | SFT step 500 | 150 | 9,600 | 3.66 M | 2,162 s | 22.2 GB | 0.94 → 0.98 | **7.2 → 7.3** | **0.004** |
| D2 | SFT step 500, filtered pool | 150 | 9,600 | 3.75 M | 2,205 s | 22.2 GB | 0.67 → 0.92 | 3.1 → 6.9 | 0.036 |

**Common to every run:**
- **GPU:** utilisation 95%; temperature mean 71 °C, max 74 °C; about 200 Wh per 150 steps on one RTX 3090.
- **Stability:** valid outputs 95–100% throughout; no non-finite loss or gradient.
- **No collapse:** NO_CALL output rate 0.23–0.52 per step, which tracks the batch's share of NO_CALL prompts (30% in the pool).

**Diagnostics:**
- **Arm D has almost no learning signal.**
  - **Why:** the SFT policy already solves the training distribution. Sampling 8 answers per prompt, all 8 are correct for 2,616 of 3,000 prompts (87%), and all 8 wrong for 51.
  - **Effect:** 90% of GRPO groups have zero advantage, and KL stays near 0.
  - **When documented:** in D-075, before any test result was read.
- **D2 (pre-registered remedy):** offline difficulty filtering kept 333 prompts (177 tool / 156 NO_CALL), cutting zero-variance groups to about 3 of 8 at the start. With 1,200 prompt draws, D2 cycles about 3.6 times over this small pool.

## 3. Dev selection (dev joint accuracy, all 837 items)

| Arm | Checkpoints | Selected |
|---|---|---|
| C | 85.1 (50), 87.5 (100), **88.1 (150)** | step 150 |
| C-ext | 88.1 (150), 88.7 (200), 89.0 (250), **89.1 (300)** | step 300 |
| D | **93.3 (50)**, 93.0 (100), 93.0 (150); SFT start 93.0 | step 50 |
| D2 | **93.2 (50)**, 93.0 (100), 93.1 (150) | step 50 |

## 4. Test results (primary composite, 2,000 items; analysed once after the freeze)

| Arm | Joint | 95% CI | NO_CALL | Correct tool | False calls | Missed | Wrong tool | Unseen tool | Family | Hard (provisional) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A base | 85.5 | [83.8, 86.9] | 71.1 | 92.9 | 28.1 | 5.3 | 1.5 | 92.0 | 69.5 | 60.8 |
| **C GRPO from base** | 91.1 | [89.8, 92.3] | 81.8 | 96.0 | 17.3 | 2.5 | 1.1 | 96.5 | 75.2 | 65.0 |
| C-ext (300 steps) | 92.3 | [91.1, 93.4] | 85.3 | 96.0 | 14.1 | 2.8 | 1.0 | 96.2 | 76.2 | 65.7 |
| B SFT (for reference) | 95.2 | [94.2, 96.1] | 90.8 | 97.5 | 8.9 | 2.3 | 0.2 | 97.7 | 81.2 | 72.0 |
| **D SFT → GRPO** | 95.1 | [94.0, 95.9] | 91.4 | 97.0 | 8.2 | 2.8 | 0.2 | 96.8 | 81.8 | 71.3 |
| D2 SFT → GRPO, filtered | 95.2 | [94.2, 96.1] | 91.5 | 97.1 | 8.2 | 2.7 | 0.2 | 97.2 | 82.0 | 71.0 |

**Pre-registered criteria (paired bootstrap; exact McNemar, Holm-adjusted for S1–S3):**

| Criterion | Δ joint | 95% CI | p (Holm) | Verdict |
|---|---:|---|---:|---|
| **S2: C − A** | **+5.65 pp** | [+4.55, +6.75] | < 1e-6 | **pass** |
| **S3: D − B** | −0.15 pp | [−0.50, +0.15] | 0.55 | **fail** (no added value) |
| S4 for C: unseen tool, C − A | +4.5 | [+2.7, +6.3] | | pass |
| S4 for C: family, C − A | +5.75 | [+3.25, +8.5] | | pass |
| S2b: C-ext − A (secondary) | +6.85 | [+5.65, +8.10] | | pass |
| S3b: D2 − B (secondary) | 0.0 | [−0.3, +0.3] | | fail |
| C-ext − C | +1.2 | [+0.55, +1.85] | | (more steps help) |
| C-ext − B | −2.9 | [−3.85, −1.95] | | (GRPO from base stays below SFT) |
| D − C | +3.95 | [+2.85, +5.1] | | |

## 5. Interpretation

1. **GRPO from the base model works,** with only a verifiable 0 / 1 decision reward:
   - +5.65 pp at 150 steps and +6.85 pp at 300, driven by NO_CALL (+10 to +14 pp) and correct-tool accuracy (+3 pp);
   - it also improves unseen tools and unseen request families.
2. **GRPO did not reach SFT at this budget.**
   - **The gap:** C-ext is 2.9 pp below SFT. Its budget was 2,400 prompt draws, 19,200 rollouts, 7.3 M processed tokens and 4,362 s, against SFT's 8,000 examples, 3.0 M tokens and 1,253 s.
   - **The trend:** gains were flattening (dev +1.0 pp from step 150 to 300).
   - **What remains:** its remaining weakness is NO_CALL (85.3 vs 90.8%).
3. **GRPO after SFT adds nothing measurable, with or without filtering.**
   - **Arm D:** the plain run is starved of signal (zero-variance groups).
   - **Arm D2:** the filtered run trains on informative prompts, but its test results equal SFT's to within ±0.3 pp. Its small changes (NO_CALL +0.7, correct tool −0.4) cancel out.
   - **Hypothesis (untested):** with a 0 / 1 reward and a policy that is already at about 95%, the remaining errors are largely ambiguous or label-noisy items.
   - **What would test it:** a human audit of SFT's residual errors.
4. **What these results are:** pilot-scale, one seed each. Seed variance is not measured.

## 6. Status

| Arm | Status |
|---|---|
| C and D | complete as pre-registered pilots |
| C-ext and D2 | complete, secondary |
| Longer GRPO from base, multiple seeds, reward variants (for example class-balanced) | not run; any reward variant would need a new pre-registration |
