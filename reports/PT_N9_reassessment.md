# Paper 1 — N9 reassessment after benchmark standardization

**Decision:** D-093.

**Status:**
- **N9 is PAUSED.** Neither Plan A nor Plan B is approved, nothing was trained, and no node was contacted.
- **Preserved:** the D-092 materials (data, code, configs, preregistered criteria in [PT_N9G](PT_N9G_preregistered_pilot_plan.md)) are unchanged. Any change would be versioned before any training.

## Recommendation: **N9 is not justified at this stage**

Do not launch it. Revisit only if the completed UTRB-v1 table **and** the deferred label validation show a real discrimination gap on unambiguous high-density items. If it is revisited, run only Plan A (E1, E1w, E2); E3 needs separate justification.

## Evidence (CPU-only; existing predictions; single seed; development-era benchmark)

### 1. There is no discrimination difference between recipes

On UTRB-v1, forced-choice accuracy is flat:

| Model | Forced choice (%) | Paired difference vs original SFT |
|---|---:|---|
| Original SFT | 82.4 | — |
| Hard-negative SFT | 81.7 | within ±0.7 pp, CI spans 0 |
| GRPO arms | 82.0–82.3 | within ±0.7 pp, CI spans 0 |

**Conclusions:**
- Ordinary SFT supplies the discrimination gain: +16.5 pp over base.
- Nothing tried since has moved it.
- That N9's losses would move it is a hypothesis, not an observation.

### 2. The high-density deficit is mostly an ambiguity problem

**Within-K forced-choice association with density** (high vs low tercile, items pooled across K, UTRB-v1; `results/UTRB_quality.json`):

| Subset | Items | Original SFT | Hard-negative SFT | Anchoring GRPO | Base |
|---|---:|---:|---:|---:|---:|
| All tool items | 2,105 | −18.1 pp | −15.6 | −15.3 | −25.3 |
| Unflagged | 1,640 | −13.4 | −10.1 | −9.1 | −17.7 |
| Unflagged and not lexically ambiguous | 1,470 | **−4.7** | **−3.5** | **−2.6** | −10.6 |

"Lexically ambiguous" means a near-duplicate for which the request offers no gold-specific token and which BM25 scores at least as high as the gold.

**Forced-choice accuracy on high-density items:**

| Subset | Items | Original SFT | Hard-negative SFT | Dynamic GRPO | Anchoring GRPO | Base |
|---|---:|---:|---:|---:|---:|---:|
| All high-density | 456 | 70.4 | 71.5 | 72.6 | 71.9 | 48.9 |
| High-density, unflagged, not lexically ambiguous | 200 | **86.0** | **89.5** | **90.5** | **90.0** | 64.5 |
| ↳ K = 100 only | 61 | 82.0 | 86.9 | 86.9 | 86.9 | 49.2 |
| No near-duplicate (density 0) | 275 | 91.3 | 93.1 | 93.1 | 93.1 | 77.8 |

**What this means:**
- **Clean high-density items are already near ceiling:** on unambiguous high-density items, trained 1.5B models reach 86–90%, against 91–93% with no near-duplicates.
- **The deficit sits on ambiguous items:** most of the "86 → 65%" high-density drop that motivated N9 (D-091) is on the 256 high-density items that are flagged or lexically ambiguous, where accuracy is about 55%. Those errors are, by construction, ones that better discrimination may not be able to fix.
- **Headroom is small:** about 3–5 pp on clean items, close to the size of N9's registered +3 pp threshold.

### 3. The N9 dataset has the same problem, more strongly

Lexical proxies on N9 diag, where no predictions exist:
- **Functional tags:** 90% of near-duplicates have a functional relation tag. About 89% have at least one request token that supports the gold over the near-duplicate.
- **Ambiguity grows with density and K:** at high density, lexically ambiguous items rise from 12% (K = 5) to 31% (K = 100), and items where some near-duplicate is lexically favoured rise from 6% to 16%. The gold is BM25-top-1 in only 59% of high-density K = 100 items, against 85% at low density.
- **Flags track the proxies:** within high density, flagged items are lexically ambiguous more than twice as often as unflagged ones (26.9% vs 11.9%).
- **Consequence:** the density–ambiguity confound in N9 diag is real. A density effect measured on it would mix discrimination with label ambiguity.
- **Not resolved:** the deferred human-validation packet (180 items; `manifests/human_validation_packet.json`) is the only way to settle it. It was prepared, not annotated.

### 4. The Kimi gap exists on legacy items but is unmeasured on UTRB-v1

On the scale set, Kimi leads original SFT by 10.6 pp at K = 100 (82.3 vs 71.7, identical items). Whether that gap survives on unambiguous items is unknown: Kimi has no UTRB-v1 predictions (≈ $19 estimated to obtain them).

### 5. Everything else is unchanged from D-092

- No methodological novelty: E2 = Click / CPO and E3 = PRO / ListNet on in-context tool names.
- The primary MDE is ≈ 3.9–5.1 pp, at or above the clean headroom.
- The pessimistic priors stand (2610.35981, 2510.14824, our own N3 / N4).

## What would change the recommendation

1. **The table is complete:** the UTRB-v1 inference plan (local window, 7B and, if approved, Kimi) is done.
2. **Kimi's lead persists where labels are clean:** Kimi (or the 7B) beats the 1.5B models by ≥ 5 pp on **unambiguous** high-density items. The current trained 1.5B level there is 86–90%.
3. **The labels hold up:** the deferred human validation confirms that most flagged high-density N9 items have one correct tool.

If all three hold, a revised N9 Plan A would be preregistered as a new version (D-092 criteria kept, changes versioned) with the primary subset restricted to validated-unambiguous items. Its power would need to be re-estimated on that smaller subset first.

## D-094 update: the completed benchmark

N9 **remains PAUSED**. The D-092 criteria are unchanged. The brief's four conditions, checked against the completed UTRB-v1 evidence:

| Condition | Evidence | Met? |
|---|---|---|
| 1. Kimi or the 7B beats the strongest small model by ≥ 5 pp on unambiguous high-density items | **Kimi:** +11.5 pp joint vs joint [+5.9, +18.1]; conservatively +7.0 [+2.5, +12.4] against the small model's forced choice (200 items, 77 requests). **7B:** −3.5 [−11.2, +4.0]. | **Kimi: yes** (point estimate ≥ 5 in both contrasts). The 7B: no. |
| 2. Supported by paired uncertainty | The joint-vs-joint CI lower bound is +5.9 (> 5). The conservative contrast's lower bound is +2.5: > 0 but < 5. | **Partly:** a gap exists; its size (≥ 5 pp) is supported only by the less conservative contrast |
| 3. Label quality established by human validation | The 180-item packet is prepared, not annotated. 30% of UTRB tool items are flagged or lexically ambiguous; the N9 diag confound is unresolved. | **No** |
| 4. The pilot has adequate statistical power | **Headroom:** the small models reach 90–90.5% forced choice on unambiguous high-density UTRB items and Kimi 97.5%, so the attainable discrimination headroom is about 7 pp. **N9 diag:** restricting the primary subset to validated-unambiguous items would shrink it well below 792 items. The D-092 MDE was already 3.9–5.1 pp on the full subset. | **No** (power would need re-estimation on the validated subset) |

**Conclusion:**
- **Science has improved:** there is now identical-item evidence that real discrimination headroom exists on clean hard items. The frontier model shows it is achievable.
- **Still not met:** two required conditions (label validation, power) remain unmet.
- **Recommendation:** keep N9 paused.
- **Next step, if pursued:** human validation of the deferred packet, then a versioned re-estimate of N9's power on validated-unambiguous items, before any training proposal.
