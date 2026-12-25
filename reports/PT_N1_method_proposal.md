# Paper 1 — N1: method proposal and pre-registered decision gates (N2–N5)

**Decision:** D-084.

**Status:** **proposal + registration** (written before any N2–N5 training). Nothing here is a result.

## 1. Arms for this window (pilots; one seed unless stated)

All arms use Qwen2.5-1.5B-Instruct, LoRA r16 / α32, the R_name interface and **the same N2 training requests**.

| Arm | Data | Method | Purpose |
|---|---|---|---|
| **S-conv** (existing) | original Paper 1 SFT set (8,000 items, K ≤ 20, original + similar distractors) | SFT (D-079 recipe) | reference |
| **S-ctrl** | N2 requests, **random** distractors, same K distribution as S-HN | SFT | matched-data control (isolates "hard negatives" from "more K / new requests") |
| **S-HN** | N2 requests, **hard negatives** (semantic + lexical + random), K ∈ {5, 10, 20, 50, 100} | SFT | H1 |
| **S-HN-cur** | the same items as S-HN, **ordered** by difficulty (K ascending, then semantic similarity); no shuffling | SFT | curriculum (N3) |
| **G-HN-uni** | from S-HN; the N2 GRPO pool (hard negatives) | GRPO, uniform sampling (D-073 recipe) | matched GRPO baseline |
| **G-HN-dyn** | from S-HN; the same pool | GRPO + **dynamic sampling** (oversample prompts and keep groups with reward variance; DAPO / Reinforce-Rej style), **same number of optimizer-step groups** and a rollout budget cap | N4-A |
| **G-HN-anchor** | from S-HN; the same pool | GRPO + **label anchoring**: in an all-wrong group, one rollout is replaced by the gold decision (LUFFY-like, with the dataset label) | N4-A / H3 |

**N4-B (graded reward):**
- **Not run as partial credit for related tools** (H4: no verifiable tool semantics; it would reward near-miss confusions).
- **Only decision-type shaping is admissible.** Example: invalid output −0.5, so invalid ranks below a wrong decision. It is a low priority; it would run only if time remains.

**N4-C (curriculum GRPO):** deferred unless S-HN-cur shows a curriculum benefit in SFT.

**N4-D (combination):** only combine components that pass §3.

## 2. Compute matching

| Arm group | Matched on |
|---|---|
| SFT arms | the same requests and the same number of optimizer steps and effective batch (16) |
| S-ctrl vs S-HN | the same K distribution, hence similar token counts (tokens reported) |
| GRPO arms | the same steps × prompts × G = 8 rollouts |

**Dynamic sampling:** G-HN-dyn generates extra rollouts. It is reported both at matched optimizer steps and with its **total rollout count**; a rollout-matched comparison is also reported if feasible.

## 3. Pre-registered decision gates

**Primary comparison:** the best GRPO arm vs **the strongest matched-data SFT baseline** (S-HN, or S-ctrl if better), on the **N2 dev split** (selection) and, after freezing, the **sealed N2 eval split.**

| Gate | Criterion (N2 eval, paired item bootstrap, request-clustered for multi-K) |
|---|---|
| G1 difficult routing | ≥ +3 pp over matched SFT on the hard track, 95% CI lower bound > 0 |
| G2 large K | Δ > 0 with CI > 0 at K = 50 and K = 100 (pooled over those K) |
| G3 no degradation | standard and NO_CALL tracks: lower 95% bound > −1 pp |
| G4 signal use | effective (mixed-group) ratio higher than G-HN-uni, from train logs |
| G5 generalisation | unseen-tool and unseen-family tracks: Δ ≥ 0, lower bound > −2 pp |

**Data-effect claim (N3):** S-HN − S-ctrl on the hard track and at K = 100, CI > 0 → "hard negatives help".

**Claims:**
- **Pilot results are exploratory.** A configuration that passes on dev is replicated over 3 seeds before any confirmatory claim.
- **If S-HN explains the gain:** report that GRPO adds nothing beyond better data.
- **If GRPO variants do not beat S-HN:** report the negative result with the signal diagnostics. Do not add more steps.

## 4. Kimi comparison

**Not run on N2 items:** no new paid Bedrock calls without authorisation.

**What remains comparable:** the targets "close the 13.9 pp hard gap / 10.4 pp K = 100 gap" are tracked only on the **existing** paired items:
- Paper 1 confirm hard (300) is already evaluated and therefore descriptive (**not** a sealed result);
- the Baseline scale benchmark.
