# Paper 1 — N6: follow-up plan after the completed GRPO pilot

> **Status note (2026-12-26):** Superseded by D-089 (N7 diagnostic, Option A executed) and D-091 (NO-GO for decision decoupling). Kept unchanged below as the historical record.

**Decision:** D-088.

**Status:** **proposal only; nothing launched.** Each step needs explicit approval.

**Superseded:** the D-086 plan's Step 1 (complete the registered N4 pilot) is done (D-087). Its Steps 2–4 were conditional on a GRPO gain over S-HN that passes the gates; that did not happen, so they are **dropped** for the difficulty-aware GRPO line.

## What the pilot settled

- **GRPO (uniform, dynamic sampling, anchoring) from S-HN:** it moves the call / no-call threshold (tool +2.7 to +4.0 pp, NO_CALL −4.7 to −8.1 pp) and does not improve selection when a call is made.
- **Difficulty-aware variants:** they add no accuracy over uniform GRPO, although dynamic sampling extracts 37% more signal per GPU-minute.
- **Gates:** G2 and G3 fail. By the registration, the method line is not scaled or replicated.

## Option A (recommended if research continues): diagnostic study of the call-threshold trade-off

A change of research question; it needs approval. Every training method so far (S-conv, S-ctrl, S-HN, curriculum, GRPO) mostly relocates the operating point between missed calls and unnecessary calls. The question is whether any of them improves the frontier.

1. **A1. Analysis only (CPU, no new runs):**
   - **Data:** plot (correct-tool accuracy, NO_CALL accuracy) operating points of every existing checkpoint on dev (SFT steps 124 / 186 / 248 for three arms; GRPO steps 25 / 50 / last for three arms).
   - **Test:** whether any arm lies beyond the frontier traced by the others.
   - **Selection-conditional accuracy:** report it (accuracy given that a call is made), so selection and calling are separated.
   - **Restriction:** dev only.
2. **A2. Call scores (one serving window, no training, about 40 min of shared-service downtime):**
   - **Measure:** first-token log-probabilities of NO_CALL vs a tool call for the existing selected checkpoints on dev (vLLM first-token logprobs).
   - **Analysis:** sweep a threshold, and compare arms at **matched call rate**. A threshold on S-HN or S-ctrl may reproduce GRPO's operating point without RL.
3. **A3. Fresh confirmation set (N2-confirm2, CPU build):**
   - **Construction:** the same builder, a different seed, disjoint pids; about 600 requests (unused eligible rows: about 2,000 unseen-tool and 2,500 seen; families limited to about 500).
   - **Audit:** with `pt_n2_audit.py`.
   - **Use:** evaluated once, after A1 / A2 fix the analysis.
   - **Rule:** the current N2 eval is not used for any further development.
4. **A4. Replication:** three seeds of S-HN and G-uni are needed only if A2 / A3 show a frontier gain. Cost: about 3 × (0.4 + 0.5) GPU-h.

## Option B: stop the methodological phase

**Write-up instead:**
- **Scope:** the pilot as a documented negative result.
- **Placement:** the manuscript's limitations / "what did not work" section. Hard negatives and difficulty-aware GRPO do not close the Kimi gap and mainly trade missed calls for unnecessary calls.
- **Cost:** none on GPU.

## Not proposed

**Experiments:**
- **No more steps or seeds of the current GRPO arms:** the registration rule says "do not add more steps".
- **No graded or partial-credit reward:** H4 already ruled it out, and the reward stays unchanged.
- **No class-weighted reward:** it would be a new method. If ever considered, it must be registered first and tested on a fresh set.

**Controls no longer needed:**
- **Anchoring control:** a supervision-matched control is unnecessary while anchoring shows no effect. If it were ever needed: SFT from the start on the 56 anchored (prompt, gold) pairs at the same step positions.

**Other work:**
- **Out of scope:** Paper 2, Bedrock calls and human annotation.

## Honest novelty assessment

**Difficulty-aware GRPO is not novel:**
- **Components:** dynamic sampling (DAPO, Reinforce-Rej) and off-policy label anchoring (LUFFY-like) are published.
- **Result here:** neither helps.

**Possible contribution:** the diagnostic finding that **routing gains from hard negatives and RL are mostly operating-point shifts, invisible in aggregate accuracy**. It needs Option A (A1–A3) before it can be claimed.
