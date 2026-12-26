# Paper 1 — evidence update v0.3 (2026-12-26): the unified benchmark

**Status:** a research evidence update, not a draft.
- v0.1 (archived draft) and v0.2 (research update) are unchanged.
- **Every number below is from UTRB-v1, a development-era benchmark that has been inspected.** None is confirmatory. Confirmation requires the sealed confirm2 after a method / protocol freeze ([plan](../../reports/PT_final_confirmation_plan.md)).
- No methodological novelty is claimed.

## Proposed framing

**An empirical, benchmarked study of how to train a small generative tool router**, with one fixed primary benchmark (identical items for 30 methods and baselines, including a 7B and a frontier model) and a sealed final confirmation set.

**Main finding:**
- Post-training recipes change the **call decision** much more than **tool discrimination**.
- Ordinary SFT supplies the discrimination gain.
- A dev-calibrated threshold reproduces later "gains".
- A frontier model's advantage lies in discrimination on clean hard items.

## Claim-to-evidence table

| # | Claim (UTRB-v1, single seed unless stated) | Evidence | Strength |
|---|---|---|---|
| 1 | SFT of a 1.5B model improves routing over its base: +13.5 pp overall, +16.5 pp forced choice | [comparison](../../reports/PT_unified_comparison.md); 3 seeds: forced 82.5 ± 0.3 | Strong (3 seeds, paired CI) |
| 2 | No later recipe improves forced-choice discrimination over SFT: hard-negative SFT, curriculum, SFT → GRPO, filtered GRPO, N4 GRPO arms, combined routers are all within ±0.7 pp of SFT or below it | forced-choice table | Strong for "no gain ≥ about 2 pp"; single seed except SFT / GRPO |
| 3 | GRPO from base is worse than SFT: forced 70.8 ± 0.6 vs 82.5 ± 0.3; extended GRPO 72.6 | multi-seed table | Strong (3 seeds) |
| 4 | Joint-routing gains of the N-phase arms (+7.3 to +8.3 pp) come from the call decision: NO_CALL 13 → 65–74%, AUROC 0.65 → 0.86. A dev-calibrated threshold on hard-negative SFT gives 71.9 vs 72.2 for the best GRPO arm. | comparison; D-088 / D-091 reproduced | Moderate: depends on UTRB's NO_CALL convention (claim 8) |
| 5 | The post-trained 1.5B matches or beats Qwen2.5-7B on identical items (7B forced −2.6 [−5.0, −0.2] vs SFT; overall −1.5) | frontier comparison | Moderate (single seed for the 7B) |
| 6 | Kimi K3.1 selects tools far better: 90.9 vs 81.6 correct tool; 97.5% on unambiguous high-density items, +7.0 [+2.5, +12.4] even against the small model's forced choice. It loses about 5.5 pp from K = 5 to 100, against 16–26 pp for the 1.5B. | frontier comparison | Moderate (77 requests in the hardest subset) |
| 7 | Most of the apparent distractor-density effect co-occurs with questionable labels or requests: within-K density association −15 to −19 pp falls to −2.6 to −6 pp on unflagged, non-lexically-ambiguous items | failure analysis §4 | Associational; lexical proxies; human validation pending |
| 8 | UTRB NO_CALL accuracy measures agreement with the N2 abstention convention: on NO_CALL items, models call tools as request-similar as correct tools | failure analysis §2 | Descriptive; a limitation of the benchmark |
| 9 | Retrieval routers without an LLM reach 42–54% overall (bge-m3 best), but are disadvantaged by N2's BM25 / embedding-mined distractors | comparison RQ1 | Moderate; construction bias stated |
| 10 | Cost: a post-trained 1.5B at an estimated $0.01–0.02 per 1,000 decisions on an owned GPU vs about $7.50 for Kimi (proxy pricing; not billing) | efficiency analysis | Estimate; environments differ |

## Must NOT be claimed

- Confirmatory evidence of any kind from UTRB-v1.
- Methodological novelty: the N9 losses are known; no new method was trained.
- That GRPO is universally ineffective. The claim is limited to this task, these recipes and budgets.
- That the small model beats Kimi overall. The overall ranking is driven by UTRB's NO_CALL convention.
- Hardware-normalised latency or efficiency comparisons.
- That distractor density *causes* errors (associational only), or that ambiguity labels are validated.
- Any Kimi forced-choice result (unsupported on Bedrock).
