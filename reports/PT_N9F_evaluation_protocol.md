# Paper 1 — N9-F: evaluation protocol

**Decision:** D-092.

**Status:** prepared, not run.

**Code:**
- `pt_eval.py` (forced choice, `--forced-only`; joint routing, `--forced`), which gains the N9 splits and a diag guard;
- `pt_n9_score.py` (teacher-forced scores);
- `pt_n9_analyze.py` (selection and registered analysis).

**Primary target:** actual tool discrimination, not call propensity.

## Evaluation sets

| Set | Role | Status |
|---|---|---|
| **N9-dev** (900 items, 100 requests) | Checkpoint selection, identical rule for all arms | open |
| **N9-diag** (5,940 items, 396 requests, matched triples, K 5–100) | **Registered pilot test** | Sealed. `pt_eval.py` and `pt_n9_score.py` refuse it unless `PT_N9_DIAG_COLLECT=1` (set only inside the approved window). Outputs are written under `sealed/` with their sha256. They are analysed only after `results/PT_N9_freeze.json` exists, and the analysis verifies the hashes. |
| **N2 eval** (3,000 items) | Secondary metrics: NO_CALL, unseen tools, held-out families, call AUROC, matched call rate; continuity with N3 / N7-B | Already inspected (D-086 onward), so descriptive / non-inferiority only |
| **N2-confirm2** (610 requests) | — | **Not evaluated.** Guard unchanged (`PT_N8_CONFIRM_APPROVED`) |

**Models:**
- E0 (historical original SFT);
- the dev-selected E1, E1w, E2;
- E3 under Plan B.
- Base and older checkpoints are already measured on N2 eval (N7-B) and are not re-run.

## Metrics

**Primary.**
- **Forced-choice correct-tool accuracy:** vLLM structured choice over the candidate names; NO_CALL impossible; invalid counted wrong.
- **Breakdowns:** by K; the registered primary subset is K ∈ {50, 100} × high density (792 items, 396 requests).
- **High density:** accuracy by density level, plus the **within-triple density effect** (high − low, same request / gold / K / length).
- **Pairwise near-duplicate discrimination:** the fraction of ND distractors with s_gold > s_ND, from teacher-forced unconstrained scores, averaged per item. Also the margin to the best ND, and score-argmax accuracy.

**Secondary (N2 eval unless stated).**
- Joint routing accuracy, NO_CALL accuracy, wrong-tool / missed-call / unnecessary-call rates.
- Call-detection AUROC (first-token S1).
- Unseen-tool and held-out-family accuracy.
- Correct-tool rate **at a matched call rate**: downward threshold matching to E1's call rate, exact, as N7-B.
- Inference latency (`latency_a`) and training cost (N9-D).

**Breakdowns reported for every primary metric:**
- K (5, 10, 20, 50, 100);
- density (low / mid / high);
- context-length tercile (rendered tokens);
- ambiguity status (flagged / unflagged; any `unclassified` ND / none);
- relation type of the chosen wrong tool (descriptive).

## Statistics

- **CIs:** request-clustered bootstrap, 10,000 resamples, seed 92003; 95% percentile intervals on paired differences over common items.
- **Gold-clustered bootstrap:** a registered sensitivity, since 239 golds back the 396 diag requests.
- **Separation of claims:** forced choice is never reported as deployable routing performance. Joint routing is a separate table, at greedy and at matched call rate.
- **Baselines:**
  - **calibrated SFT:** E1 at its dev-calibrated threshold (N7-B method) on N2 eval;
  - **historical:** E0 and the N7-B models (S-conv, S-HN, GRPO) on N2 eval forced choice.

## Kimi K3.1

- **Existing predictions only;** no new Bedrock requests.
- **Usable:** only where the items are identical (the D-082 / D-083 benchmark items) and the protocol is compatible. Kimi predictions are joint-routing greedy outputs, so they are comparable to our models' joint or forced outputs on those same items, never to N9-diag.
- **Diag:** N9-diag is new, so **no Kimi comparison is possible on it**. The N7-E identical-item Kimi analysis stays the reference for the Kimi gap.

## Stopping and integrity rules

- **Freeze before analysis:** the dev selection and freeze are written before any diag or N2-eval output of the selected models is read. A changed sealed file aborts the analysis.
- **No unregistered methods:** no metric, scoring method, subset or threshold is added after outputs are observed. Anything post hoc is labelled exploratory.
