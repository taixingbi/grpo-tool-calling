> **Status: historical draft (Historical Agent Execution Research, Phases 0–4H; archived by D-065, renamed in D-072).** Not part of the current papers.

# Paper limitations

**Scope:** the whole project, Phases 0 to 4-H. Each limitation says what it affects and how the paper should word claims because of it. Phase-specific details are in the phase reports.

## 1. Scale and compute

- **Model scale:** one model, Qwen2.5-1.5B-Instruct. The 7B scaling check planned in the spec was never run. No claim should be made about larger models.
- **Training budget:** small and fixed. SFT runs are 60–312 LoRA steps; GRPO pilots are 15–40 steps. A negative GRPO result means "no transferable gain at this budget and this reward". It does not mean GRPO cannot help.
- **Hardware:** one shared RTX 3090, inside bounded windows. This ruled out long runs, large group sizes and full-parameter training.

## 2. Environment and evaluation distribution

- **One synthetic environment.** Every executable-agent result comes from one deterministic environment written for this project: the synthetic world, its 15 original tools, 4 P4-G tools and 15 P4-H domain tools. **No cross-environment generalization is claimed.** "Unseen tool", "unseen family" and "unseen domain" all mean unseen *within this environment*.
- **Same author and code.** Training and evaluation families share an author, a code base, the world builder and the generic validator check types. Text-level independence was audited (exact, near-duplicate and template overlap). Independence of task logic was not achieved, and is stated as a limitation of each set:
  - **P4-H:** one family logic generates the training, dev and confirm tasks in three different domains. The confirm set therefore measures transfer of the *trained skill types* to unseen tools, argument names, units and wordings. It does not measure transfer to unseen skill types.
- **Historical evaluation overlap.** Before P4-G, the confirmation sets were not text-independent of the earlier holdouts:
  - the P4-F confirm set shares 148 exact prompts and 343 of 402 templates with the P3 holdouts;
  - P4-E confirm overlaps the same way.

  P4-E/P4-F "confirmatory" numbers should be described as **regression-style** (same templates, new instances), not as tests on new distributions.
- **Rankings depend on the evaluation distribution.** T3s43 is 4.2 pp below s20w on the P4-F confirm set and 24.3 pp above it on the independent P4-G confirm set.
  - No checkpoint should be called best overall.
  - Absolute scores from different sets must not be compared as if they came from one test set.
- **Reused evaluation sets.** Each confirm set was used once for its phase decision. Later phases re-used some of them as regression checks: P4-F confirm, P4-G confirm, BFCL ST holdout, and both BFCL MT halves. No untouched BFCL subset remains.
- **Small sets and few clusters.**
  - Environment confirm sets have 192–402 tasks in 24–40 template clusters. Template-clustered CIs are roughly ±10–15 pp, and per-family numbers rest on 16–30 tasks.
  - The P4-H dev and confirm sets use only 6 and 8 world fixtures respectively; tasks sharing a fixture are correlated.
- **Synthetic difficulty and validators.** Strict checks (for example, an answer that must name the holiday, or must give a date in one of five formats) can fail a correct but differently worded answer. All models are scored by the same checks, but absolute success rates depend on them.

## 3. Statistics and selection

- **Seeds.** Seed variance was measured only in P4-F (2 seeds) and P4-H (3 seeds for the primary recipe), and it is large where measured: two P4-F seeds differ by 22 pp in BFCL MT force-quit and by 6 pp on GSM8K. Single-seed results from P2–P4-E (and P4-H's H1 and H3) carry unknown seed variance.
- **Selection effects.** Several phases picked a checkpoint on dev and then confirmed it once: P2 mixture, P4 arms, P4-E SFT/GRPO, P4-F "best failing". Dev gains often did not replicate on confirm (P4-E GRPO +5 pp on dev, −0.75 on confirm), so dev numbers are optimistic by construction.
- **Equivalence.** A nonsignificant change is never reported as "no effect". Several "within threshold" statements rely on point estimates whose CIs include material regressions.
- **Multiple comparisons.** Many metrics × models × sets are reported without a family-wise correction. Pre-registered primary comparisons are marked as such. Everything else is exploratory.
- **Post-hoc corrections.** Analysis bugs found after results were seen were fixed and disclosed. None changed thresholds or data:
  - the P4-G BFCL lookup;
  - float rounding at a gate threshold;
  - the P4-F `--pairs` argument order.

## 4. Interpretation

- **Timezone erratum.** The P4-F "failure to continue to an unseen tool" interpretation of the timezone tasks was wrong. No model calls `convert_timezone`. The regression was an **omitted `timezone` argument** (T3s43 drops it in 23/30 env-format cases). The P4-F reports keep their original text, with the erratum in D-061 and the P4-G/P4-H analyses.
- **Taxonomies are heuristic.** Failure classes in P3, P4-F, P4-G and P4-H are assigned by first-matching rules against reference paths. Alternative valid solutions can be mislabelled, and the labels are approximate diagnostics, not ground truth.
- **Oracle diagnostics are not deployable.** The P4-G C4 controller and every oracle-derived decision state use hidden task specifications. They give upper bounds only.
- **Reward-design dependence.** GRPO results depend on the R3/R4 rewards, calibrated on this environment. A different reward could behave differently.
- **No human evaluation.** Answer quality is judged only by programmatic checks.

## 5. External capability checks

- **Subsets.** GSM8K, IFEval and NQ-Open are evaluated on 150–200-item subsets with a simplified IFEval scorer (`ifeval_lite`; 21 instruction types). P4-H adds fresh, previously untouched subsets. Earlier phases reused one fixed subset, which is a regression check, not a confirmation.
- **BFCL multi-turn** runs through a safe local executor that was audited as equivalent to the official one (P3), not through the official harness end to end.
- **Single prompt format per benchmark,** apart from the env / plain contrast in P4-F to P4-H.

## 6. Scope of claims the evidence supports

- **Supported, within this environment and model:**
  - SFT trades tool-call precision against recall and termination;
  - execution-verified demonstrations unlock multi-step and retry skills that GRPO alone did not reach at this budget;
  - each corrective SFT moved the invocation / termination trade-off rather than removing it;
  - a deterministic guard removes repeat loops at no cost.
- **Not supported:** GRPO improves agent tool calling in general; any checkpoint is best overall; results transfer to other environments, other model sizes or real APIs.
