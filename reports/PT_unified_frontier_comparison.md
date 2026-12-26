# Paper 1 — Small vs Qwen 7B vs Kimi K3.1 on identical UTRB-v1 items (D-094)

**Protocol and comparability:**
- **Shared protocol:** joint routing on the identical 2,840 items with the R_name prompt and scorer.
- **Forced choice:** available for the local models only; Kimi has no constrained decoding on Bedrock.
- **Seeds:** single seed per row except original SFT / GRPO (3 seeds; see the comparison).
- **Status:** development-era benchmark, not confirmatory.
- **Selection bias, stated:** "Best small" is chosen on the evaluated metric itself, which **favours the small model**.

## Headline (joint routing)

| Method | Overall | NO_CALL | Correct tool | K = 100 | High density (456) | Unambiguous high density (200) | Overall vs original SFT |
|---|---:|---:|---:|---:|---:|---:|---|
| Kimi K3.1 | 69.4 | **7.8** | **90.9** | 66.7 | **85.8** | **97.5** | +5.5 [+3.4, +7.7] |
| Best small, overall (uniform / anchoring GRPO) | **72.2** | 64.8–64.9 | 74.7 | 60.7–61.8 | 64.3–65.1 | 80.5–82.0 | +8.3 [+5.3, +11.3] |
| Original SFT (3 seeds: mean ± sd) | 64.1 ± 0.5 | 14.1 ± 0.9 | 81.6 ± 0.6 | 56.3 ± 0.9 | 69.7 ± 0.2 | 85.2 ± 0.8 | reference (s42) |
| Qwen2.5-7B-Instruct | 62.4 | 20.7 | 76.9 | 55.1 | 66.0 | 82.5 | −1.5 [−3.6, +0.6] |
| Qwen2.5-1.5B base | 50.4 | 14.0 | 63.0 | 37.7 | 48.0 | 62.5 | −13.5 [−15.6, −11.4] |

## Paired contrasts (request-clustered bootstrap)

| Contrast | Items (requests) | Δ pp [95% CI] |
|---|---|---|
| Kimi − best small (overall, joint) | 2,840 (568) | **−2.8 [−6.4, +1.1]** |
| Kimi − best small on unambiguous high density (correct tool, joint vs joint; small = SFT s44) | 200 (77) | **+11.5 [+5.9, +18.1]** |
| Kimi (joint) − best small **forced choice** on unambiguous high density (conservative; small = dynamic GRPO) | 200 (77) | **+7.0 [+2.5, +12.4]** |
| Kimi (joint) − best small forced on all high density | 456 (159) | +13.2 [+7.6, +18.7] |
| 7B − best small (overall) | 2,840 (568) | −9.8 [−12.8, −6.8] |
| 7B − best small on unambiguous high density (joint) | 200 (77) | −3.5 [−11.2, +4.0] |
| 7B forced − best small forced on unambiguous high density | 200 (77) | −7.0 [−12.4, −2.4] |
| 7B forced − original SFT forced (all tool items) | 2,105 (568) | −2.6 [−5.0, −0.2] |

## Interpretation

1. **Tool selection: Kimi is clearly stronger.**
   - Correct-tool rate is 90.9 vs 81.6 (original SFT) and 74.7 (best joint small).
   - It is stronger in every subset: seen 88.7, unseen 95.2, held-out families 89.4, high density 85.8.
   - On the 200 unambiguous high-density items Kimi reaches 97.5% (joint, so missed calls count against it). The best small model's *forced* choice is 90.5%.
   - The gap is real but measured on only 77 requests, so the interval is wide.
2. **NO_CALL: Kimi almost never abstains on UTRB's NO_CALL items** (7.8%).
   - These NO_CALL items offer tools that are about as similar to the request as correct tools on tool items (bge-m3 cosine 0.607 vs 0.610 for Kimi; [failure analysis](PT_unified_failure_analysis.md)).
   - That is a property of the N2 NO_CALL construction (request-matched "plausible" tools), which only the N2-trained arms were trained on.
   - **Kimi's lower overall score is therefore a NO_CALL-convention effect, not a tool-selection deficit.** The overall ranking of Kimi against N2-trained arms should not be read as "the small model is better".
3. **The 7B does not beat the post-trained 1.5B.**
   - Correct tool is 76.9 vs 81.6 for original SFT.
   - Forced choice is 79.8 vs 82.4, −2.6 [−5.0, −0.2].
   - NO_CALL is 20.7.
   - On unambiguous high-density items the 7B is level with or below the small models.
4. **Scale:** Kimi degrades least with K (72.2 → 66.7 overall; correct tool by K in the primary table). The 1.5B models lose 16–26 pp overall from K = 5 to 100 (original SFT 16.4, N-phase arms about 22, base 26.4); the 7B loses 19.7.

## RQ answers

- **RQ3: post-trained 1.5B vs the 7B and Kimi.**
  - The post-trained 1.5B **matches or beats the 7B** on every metric.
  - It **trails Kimi on tool selection by about 9–17 pp** depending on subset (forced-choice upper bound for the small model: −7 pp on unambiguous high density).
  - It **beats Kimi on UTRB's NO_CALL convention**, which it was trained on.
- **RQ6 (second part):**
  - **Kimi:** yes, it outperforms the strongest small model on unambiguous high-density items. The joint-vs-joint contrast is +11.5 pp with CI lower bound +5.9. The conservative joint-vs-forced contrast is +7.0, with lower bound +2.5.
  - **The 7B:** no.
