# Phase 4-G — Offline replay screening (CPU, before any GPU use)

- **Script:** `scripts/p4g_offline_replay.py`, output `results/P4G_offline_replay.json`.
- **Input:** the recorded P4-F final-window traces, 7 frozen models × 2 prompt formats × 402 confirm tasks, 5,628 episodes.
- **What it does:** the deterministic guard (C1) is applied to each recorded call in order, with the observable state rebuilt from the recording.

**What replay can and cannot show.** A block changes everything after it, so only the **first** would-be intervention in an episode is a real divergence point, and nothing below is a counterfactual success. Replay measures:
- where the guard would act;
- whether the call it would block was useless *as recorded*;
- which failure classes it reaches.

Only the live window measures task success.

## Labels

A would-be block is **justified** if the call, as recorded, brought nothing new. That means one of:
- an identical repeat whose recorded result equals the earlier one;
- an identical repeat of a non-retryable error that failed again;
- a call the environment rejected anyway (unknown tool or missing required argument);
- a call on the last turn, which always ends in `max_turns`.

It is **unjustified** (a false positive) if the recorded call returned new information or succeeded where blocking would have prevented it.

## Results: first would-be intervention per episode

| Model:format | episodes intervened / 402 | justified | unjustified | on successful episodes | looping episodes reached | first-rule mix |
|---|---:|---:|---:|---:|---|---|
| base:env | 4 | 4 | 0 | 0 | 0/0 | missing_required 4 |
| E2:env | 10 | 10 | 0 | 0 | 0/0 | missing_required 10 |
| d020:env | 11 | 11 | 0 | 0 | 0/0 | missing_required 10, unknown 1 |
| **s20w:env** | **49** | **49** | **0** | **0** | **43/43** | duplicate 20, permanent-repeat 22, unknown 7 |
| s20w:plain | 97 | 92 | 5 | 10 | 79/79 | duplicate 46, permanent-repeat 45, final-turn 3, … |
| gs030:env | 74 | 74 | 0 | 4 | 57/57 | permanent-repeat 36, duplicate 32, … |
| gs030:plain | 131 | 128 | 3 | 17 | 107/107 | duplicate 77, permanent-repeat 47, … |
| T3:env | 37 | 37 | 0 | 0 | 33/33 | permanent-repeat 15, duplicate 10, unknown 10, final-turn 2 |
| **T3s43:env** | 35 | 35 | 0 | 0 | 18/18 | unknown 15, permanent-repeat 10, final-turn 5, duplicate 4 |
| T3s43:plain | 41 | 41 | 0 | 0 | 33/33 | duplicate 19, unknown 10, permanent-repeat 9, … |

"Looping episodes" are those with an identical repeat of a successful call, or that end by a limit.

Reading:
- **False-positive rate of the first intervention:** 0% for s20w env; 5.2% (5/97) for s20w plain; 2.3% (3/131) for gs030 plain; 0% elsewhere.
- **The unjustified cases** are identical repeats whose recorded result differed. In the plain format they are writes repeated after state changed, which the read/write name heuristic misclassified.
- **Loop false-negative rate:** 0 for every model. Every looping episode would get at least one intervention.
- **Successful episodes touched:** none for s20w env, 10 for s20w plain and 17 for gs030 plain. In those episodes the policy recovered after a useless repeat; blocking the repeat should not hurt, but replay can't prove that.

## Which failures the guard can reach (s20w)

| Failure class (s20w env, n failed) | reached by C1 | s20w plain | reached |
|---|---:|---:|---:|
| repeated calls after success (27) | **27** | 44 | **44** |
| permanent-failure handling (8) | **8** | 8 | **8** |
| premature termination (43) | 5 | 39 | 12 |
| incorrect tool selection (13) | 5 | 13 | 7 |
| failure to continue to an unseen tool (12) | 1 | 19 | 6 |
| incorrect semantic arguments (32) | 0 | 26 | 2 |
| incorrect final answer (32) | 0 | 20 | 0 |
| missing required information (8) | 0 | 8 | 0 |
| other (3 / 8) | 3 | 8 | 8 |

- **Detectable repeated-call loops:** all of them, i.e. 27/27 env and 44/44 plain repeat failures, plus every permanent-failure loop.
- **Detectable unnecessary calls:** none at the first call. The guard has no rule for "a tool was not needed" and would need semantics for it (C2/C3).
- **Detectable premature termination:** none. The guard never acts on answers; the 5 and 12 "premature" episodes it reaches are reached through an earlier repeat.
- **Recoverable failures incorrectly terminated:** 0. Retryable errors get 3 identical attempts before `retry_limit`, and no recorded transient retry was blocked.

## Legitimate calls on reference trajectories

| Reference trajectories | calls | blocked |
|---|---:|---:|
| Oracle paths (P3 full, P4-F confirm, P4-G dev + confirm: 1,956 tasks) | 1,956 tasks' oracle steps | **0** |
| Alternative valid paths | | 134: all tolerated-but-redundant steps (a second identical call after a permanent failure, 84; identical re-reads in H2 "repeat" alternatives, 50). Each returns an observation identical to an earlier one. |
| Necessary calls blocked | 3,830 reference calls in total | **0** |

Polling (P4-G P04, k identical calls until the report is ready) and transient retries (G1, G6, P11) are never blocked.

## Screening decision

There is a clear opportunity for the deterministic layer:
- **What C1 could address:** on s20w, roughly 9% of env episodes (35/402) are repeat or permanent-failure failures, and 13% (52/402) in the plain format.
- **Precision:** 97.7% by first intervention (217/222 justified across the 4 env/plain cells of s20w and T3s43).

**What only a live run can test:**
- whether a blocked policy then does the right thing;
- the semantic classes (premature termination, unnecessary first calls, missing user information), which only the C2/C3 judge can address. Their decision accuracy can only be measured with inference.

A bounded live window was therefore justified (D-061) and run once (`P4G_live_evaluation.md`).
