# Phase 4-G — Final comparison and decision

- **Data:** `results/P4G_comparison.json` (live), `results/P4G_offline_replay.json`, `results/P4G_root_cause.json`, `results/P4G_independence_audit.json`.
- **Setup:** one GPU window on gpu-node-1. No training, and no model weights changed. Gates were pre-registered in D-061 before the live run; the outcome is recorded in D-062.

## Summary

| P4-G confirm (288, env) | Success Δ vs s20w [95% CI] | Unseen tool | Premature term. | Unnecessary calls | Repeats exec. / proposed per 100 | Extra latency | Gates |
|---|---|---:|---:|---:|---|---:|:-:|
| s20w C0 | 20.5% | 25.0 | 29.2 | 56.9 | 67.7 / 67.7 | — | ref |
| **C1 deterministic guard** | +3.8 [−4.2, +14.6], p = 0.052 | 21.5 | 29.2 | 51.4 | 0.0 / 47.2 | −13% | **8/8** |
| C2 prompt judge (frozen 1.5B) | −0.3 [−10.4, +8.7] | 16.0 | **37.5** | 50.0 | 23.3 / 23.3 | **+240%** | 5/8 |
| C3 hybrid | +6.3 [−2.8, +17.0], p = 0.011 | 20.8 | **33.3** | 48.6 | 0.0 / 29.2 | +144% | 6/8 |
| C4 oracle (diagnostic only) | +9.7 [−2.1, +23.3] | 34.7 | 29.6 | 48.6 | 1.4 / 37.9 | −5% | (8/8) |
| T3s43 C0 (P4-F, no controller) | **+24.3 [+9.4, +39.9]** | 40.3 | 42.6 | 33.3 | 4.9 / 4.9 | −51% | n/a |

| Consistency of the success effect | P4-G dev | P4-G confirm, plain | P4-F confirm (exploratory) |
|---|---|---|---|
| C1 | **−3.6 [−10.9, +1.0], p = 0.039** | +3.1 [0.0, +9.0] | 0.0 [−1.0, +1.0] |
| C3 | +1.6 [−7.3, +8.9] | +3.5 [−8.3, +14.2] | **−3.7 [−10.3, +2.0], p = 0.028** |
| C4 | +14.1 [+4.2, +26.6] | +9.0 [−0.4, +21.9] | +2.7 [−1.5, +8.5] |
| T3s43 | +20.3 [+8.3, +34.4] | +8.0 [−9.4, +25.4] | −4.2 [−14.3, +5.2] |

| External | s20w C0 | C1 | T3s43 |
|---|---:|---:|---:|
| BFCL MT odd scenarios: accuracy | 1.50 | 2.25 (+0.75 [−0.5, +2.25]) | 4.00 |
| BFCL MT: force-quit | 74.3 | **26.0** | 19.5 |
| GSM8K with tools offered (executed) | 11.2 | 10.0 (−1.2, p = 0.38) | 60.4 |

C2/C3/C4 on GSM-tools: 9.2–9.6%. BFCL ST and GSM8K without tools are unaffected by construction for C1. C2/C3 were not run on BFCL.

## Answers

**1. Can information sufficiency be inferred reliably from observable execution state?**

Only its objectively verifiable part:
- **Deterministic rules work.** Identical successful repeats, permanent-error repeats, the retry limit, schema and budget are detected with 97.7% first-intervention precision offline, and 0 necessary calls are blocked on 3,830 reference calls.
- **The semantic part doesn't, at this scale.** Whether the results answer the request and every requested action is done is beyond the frozen base 1.5B judge:
  - 56.7% stop/continue accuracy and 38.5% 5-way accuracy over 1,020 consults;
  - 34% objection precision on P4-G confirm and 4% on P4-F confirm;
  - it almost never says CALL (18 of 1,020).
- **The policies are similar.** s20w's own stop/continue decisions are 85% correct on P4-F templates but 48% on P4-G; T3s43's are 85% and 77%.

**2. Can an external controller reduce over-calling without increasing premature termination?**

Yes for the deterministic guard, and only modestly:
- executed identical repeats fall from 67.7 to 0 per 100 episodes (proposed repeats fall only to 47.2, so the policy keeps trying);
- calls per episode fall from 3.47 to 1.34;
- unnecessary calls on no-tool tasks fall from 56.9 to 51.4% (n = 72);
- BFCL MT force-quits fall from 74% to 26%;
- premature termination is unchanged (29.2 → 29.2).

The prompt-based judge reduces over-calling *by increasing premature termination* (+8.3 pp for C2, +4.1 pp for C3). That's the same trade-off the training interventions showed, now produced at inference time.

**3. Does the controller preserve unseen-tool generalization?**

Within the pre-registered tolerance, but it doesn't improve it:
- C1 −3.5 [−12.5, +4.2] and C3 −4.2 [−13.9, +4.9];
- C2 fails the gate at −9.0;
- only the oracle diagnostic improves it, +9.7 [−10.4, +31.9].

**4. Does it improve actual task success?**

Not reliably:
- **C1:** +3.8 pp on P4-G confirm (CI includes 0, p = 0.052) and +3.1 on the plain format, but **−3.6 pp on P4-G dev (p = 0.039)** and 0.0 on P4-F confirm. The dev harm has a mechanism: after a permanent error, the blocked policy never sees a new observation and runs out of turns (P12: 6 → 0 on dev, 2 → 0 on confirm), because the extra "answer now" turn is only granted by the final-turn rule.
- **C3:** +6.3 on confirm (p = 0.011) but −3.7 on P4-F confirm (p = 0.028).
- **The oracle ceiling is modest:** +9.7 on confirm, +14.1 on dev, +2.7 on P4-F. Through this intervention channel, perfect decisions recover at most about 10 pp, because most of s20w's P4-G failures are not decision errors:
  - it invents arguments instead of searching (P01);
  - it guesses instead of asking (P07);
  - it reads instead of writing (P10);
  - its answers are incomplete after a correct note (P04).

  A controller that only says *when* can't supply *what*.

**5. What is its inference overhead?**

Per P4-G confirm episode:
- **C1:** no model calls. Total model latency drops 13% (1.80 vs 2.07 s), and wall time 18 vs 20 s per run.
- **C2:** 3.5 judge calls, about 3.5k prompt tokens and 3.5 s judge latency, plus 1.6 objections that each cost an extra policy generation. Total model latency rises 240% (7.0 s); wall time is 68 s.
- **C3:** 1.6 judge calls and 1.4k tokens; +144% latency (5.1 s).
- **Memory:** the judge needs its own model instance, 0.40 of a 24 GB GPU.

**6. Is further controller research justified?**

Only narrowly:
- **The deterministic guard is worth keeping** as harness hygiene. It is free, it removes repeat loops (including the BFCL MT force-quits), and it needs one design fix: any block on the last turn should grant the "answer now" generation.
- **Prompt-based sufficiency judging with a frozen same-size model is not worth pursuing.** It is less accurate than the policy it supervises and it more than doubles cost.
- **A stronger or trained judge would be a different study.** It needs a larger model or training, and both need approval. The oracle ceiling of about 10 pp bounds what any decision-only controller can add on these tasks.

**7. Is further SFT or GRPO justified?**

- **GRPO: no.** No checkpoint passes its gates on independent data, and none of the controllers fixes the failures GRPO would have to optimize over.
- **An important new observation for model selection: the s20w vs T3s43 ranking reverses between evaluation sets.**
  - On P4-F confirm, which shares 85% of its templates with the P3 holdouts, T3s43 is −4.2 vs s20w, reproduced here.
  - On the independent P4-G sets, T3s43 is +24.3 [+9.4, +39.9] on confirm and +20.3 on dev. Its gains come from clarification (P07 24/24 vs 0/24), write-then-report (13 vs 0), permanent-failure handling (24 vs 2) and GSM-with-tools (60 vs 11).

  The P4-F NO-GO for T3s43 rested on the less independent set. T3s43's weakness on unseen tools is the omitted `timezone` argument (erratum in D-061), a semantic-argument problem.
- **Any further SFT should target argument filling and clarification, and be selected on independent data.** Examples: P01 (search before using an id), P10 (do the requested write), and X2-style optional arguments the user did state. That needs a new approval. No SFT or GRPO was run in this phase.

**8. Is the project ready for a paper-focused consolidation?**

Yes. Phases 2–4-G form a complete, pre-registered sequence. Each intervention moved the same invocation/termination trade-off rather than removing it:
- SFT → over-calling;
- no-tool calibration → refusals;
- balanced execution SFT → loops;
- corrective SFT → premature stopping and lost arguments;
- frozen-judge controller → premature stopping.

The sequence also includes measured evaluation-set dependence and a deterministic guard that removes loops at no cost. Further training or controller work is better motivated after consolidation, with P4-G-style independent evaluation sets as the standard.

## Limitations

- **Single generator and author.** P4-G confirm is independent of earlier data at the prompt, template and tool level, but not in authorship, world fixtures or validators. Results are confirmatory only within this environment.
- **Modest samples.** n = 288 (confirm) and 192 (dev), with 24 per family. Template-cluster CIs are wide (about ±10–15 pp), and several family-level effects rest on 24 tasks.
- **Recovery denominators vary by condition** (episodes that met a recoverable error), so that metric is noisy.
- **Gate 5 is met by construction** for blocking controllers. Proposed repeats fall only 30% under C1.
- **P03 validator strictness.** "Yes" answers must name the holiday. This is frozen and applied equally to every condition, and it lowers absolute P03 scores.
- **One judge model, one prompt, no tuning (by design).** Larger judges, few-shot judges and trained judges were not tested.
- **External coverage.** C2/C3 were not run on BFCL ST or MT, and plain-format results are secondary.
- **Two post-hoc analysis fixes, neither changing a threshold or any data:**
  - a lookup bug in reading the BFCL scored file;
  - float rounding at the gate-4 threshold. C2 recovery is exactly −5.0 pp, which now counts as a pass.
