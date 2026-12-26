# Paper 1 — N9-G: preregistered pilot plan

> **Status (D-093):** N9 is **PAUSED**. Neither Plan A nor Plan B is approved; nothing was trained. The criteria below are preserved unchanged. Reassessment after benchmark standardization: [PT_N9_reassessment.md](PT_N9_reassessment.md) (N9 not justified at this stage).

**Decision:** D-092.

**Status:** **frozen before any N9 training** (this commit). **Not approved, not launched.** The criteria constants are also in `pt_n9_analyze.py` (`CRIT`); the freeze records that file's sha256.

## Research question (empirical framing, per N9-A)

Under a length-matched, controlled distractor-density design, does adding a candidate-normalised likelihood loss (E2: InfoNCE over mined functional near-duplicates) to SFT improve a 1.5B generative selector's forced-choice accuracy among functionally distinct near-duplicates at large K, beyond matched-data SFT (E1) **and** name-weighted SFT (E1w)?

## Single primary comparison and multiplicity

- **Primary subset:** N9-diag, K ∈ {50, 100}, high density. That is 792 items from 396 requests, the two K levels of each request.
- **H1 (primary):**
  - Δ1 = forced-choice accuracy(E2) − accuracy(E1).
  - **Pass:** Δ1 ≥ +3.0 pp **and** the 95% request-clustered bootstrap CI lower bound > 0.
- **H2 (fixed sequence, tested only if H1 passes, at the same α):**
  - Δ2 = accuracy(E2) − accuracy(E1w) on the same subset.
  - **Pass:** CI lower bound > 0.
  - The fixed-sequence procedure controls the family-wise error for {H1, H2} with no α split.
- **E3:** exploratory under Plan B (E3 vs E1 and vs E1w, the same subset). It is not part of the gate and gets no multiplicity claim.

## Secondary gating criteria (all required for GO)

| ID | Criterion | Threshold |
|---|---|---|
| C3 | Scale | Δ1 > 0 at K = 50 **and** at K = 100 separately (point estimates, high density) |
| C4 | Discrimination, not call propensity | The primary metric is forced choice (call-neutral by construction). **Also:** pairwise ND discrimination (teacher-forced) E2 − E1 > 0 on the primary subset; **and** N2-eval correct-tool rate of E2 at E1's call rate − E1 ≥ −1.0 pp |
| C5 | Non-degradation (N2 eval, inspected; point estimates, CIs reported) | NO_CALL accuracy E2 − E1 ≥ −3.0 pp; unseen-tool and held-out-family correct-tool accuracy E2 − E1 ≥ −2.0 pp each |
| C6 | Compute | E2 `train_s` ≤ 1.25 × E1. Otherwise a compute-matched SFT control is needed before attribution, and the outcome is at most CONDITIONAL. |

## Outcomes (computed by `pt_n9_analyze.py`)

| Outcome | Condition | Next step |
|---|---|---|
| **GO** | H1 ∧ H2 ∧ C3 ∧ C4 ∧ C5 ∧ C6 | 3-seed replication (separate approval), then the follow-up controls (N9-D) and, only after replication, any confirm2 evaluation (separate approval) |
| **NO-GO (supervision)** | H1 passes and H2 fails | The gain is attributable to extra name-token weight, not the loss |
| **CONDITIONAL** | H1 ∧ H2 pass, a C-criterion fails | Report it; no replication without a revised plan |
| **NO-GO** | H1 fails | Close the line and keep the null |

## Registered sensitivities and descriptives (not gating)

**Sensitivities:**
- H1 on unflagged items;
- H1 on items with no `unclassified` ND;
- H1 with gold-clustered bootstrap.

**Descriptives:**
- all metrics by K × density;
- the within-triple density effect per model, including E0 (the controlled test of the N7-E association);
- context-length terciles;
- relation types;
- teacher-forced score-argmax accuracy.

## Statistical power (`results/PT_N9_power.json`)

**Method.**
- **Proxy:** paired N7-B forced-choice outputs on N2 eval, K = 50 / 100, the same requests at both K. That mirrors the 2-items-per-request structure of the primary subset.
- **SE:** sd of per-request paired differences / √396.
- **MDE:** 80% power, two-sided α = .05.

| Proxy pair | K 50 / 100, all items: MDE (pp) | K 50 / 100, high-density tercile: MDE (pp) | Tercile, gold-clustered ρ = 0.3 |
|---|---:|---:|---:|
| S-conv vs S-HN | 3.41 | 4.40 | 4.81 |
| S-conv vs S-ctrl | 3.19 | 3.93 | 4.30 |
| S-HN vs S-ctrl | 3.64 | 4.50 | 4.92 |
| S-HN vs S-cur | 4.07 | 5.12 | 5.61 |
| S-ctrl vs S-cur | 3.93 | 4.82 | 5.28 |
| GRPO start vs uni (near-identical models) | 0.87 | 1.19 | 1.31 |

**What this means.**
- E2 and E1 share data and seed and differ only in the loss, so their discordance should lie between the GRPO pair and the SFT-recipe pairs.
- Against the SFT-recipe pairs (the conservative proxy), the primary test has **about 40–60% power for a true +3 pp effect** and **≥ 80% for ≥ 4–5 pp**.
- N9-diag high density is harder than the N2 high tercile (24 NDs at K = 100), so discordance may be higher still.
- The +3 pp threshold adds little beyond "CI > 0": at these SEs, CI > 0 already needs an observed Δ ≥ ~2.7–3.6 pp.
- **The pilot is therefore a screening pilot for effects ≥ ~5 pp.** A miss is not evidence of no effect. The threshold is **not** lowered.
- Supply is the binding limit: 496 independent requests in total ([PT_N9B](PT_N9B_distractor_density_dataset.md)).

## GPU execution proposal (prepared; requires explicit approval)

**Constraints:** gpu-node-1 only (RTX 3090, 24 GB); never gpu-node-2. The shared 7B vLLM service (~20 GB) must be stopped for every window.

| Window | Plan | Content | Expected GPU time | Shared 7B downtime | Watchdog |
|---|---|---|---|---|---|
| W1 training | `scripts/gpu/plans/pt_n9_w1.plan` | Pack check (~3 min), preflight (~3–5 min), E1, E1w, E2 (~22–26 min each); E3 only if `window/n9_planB` exists (~24–29 min) | **Plan A ≈ 1.2 GPU-h**; Plan B ≈ 1.6 GPU-h | Plan A ≈ 80 min; Plan B ≈ 107 min (+ ~5 min stop / restore) | 100 / 130 min (`n9_end_s.txt` gates each arm on E1's measured time) |
| W2 inference | `pt_n9_w2.plan` + `_jobs.txt` | Phase n9dev: 9 adapters (Plan B 12) × 900 dev items, forced choice. Then `--select` writes the freeze and copies the selection to the node. Phase n9sel: E0 + 3 (4) selected models × 5,940 diag items, sealed. | ~32–41k requests at ~25 req/s (N7-B rate) | ≈ 30–38 min | 45 min |
| W3 inference | `pt_n9_w3.plan` + `_jobs.txt` | Phase n9sel: N2 eval joint + forced, 4 (5) models × ~5.25k requests. Then, with vLLM stopped, HF teacher-forced scoring, ~4 min per model. | ~14–18 min vLLM + 16–20 min HF | ≈ 35–43 min | 45 min |

**Budget.**
- The brief's target (~1.2 GPU-h of training and two 30–40 min inference windows) is met **only by Plan A (E1, E1w, E2)**.
- Adding E3 makes **≈ 1.6 GPU-h of training** and pushes W2 / W3 to the top of the range. This is the revised estimate; the budget is not raised silently.
- **W1 downtime (~80 min) exceeds the 60-minute downtime norm** of the inference windows and needs explicit approval. The precedent is the ~2 h GRPO window (D-087).

**OOM recovery.**
- **Preflight:** memory failures are caught by the preflight (batch 2 → 1 under the 21 GB limit, `expandable_segments`).
- **Mid-arm OOM:** an OOM during an arm aborts the plan. `p2_window.sh` stops at the first failed job, and the EXIT trap restores the service.
- **No automatic retry:** nothing is retried with changed settings. A rerun needs a new approval, and completed arms are kept.

**Safe-stop conditions (any one stops the window and restores the 7B):**
- the pack check fails (> 0.05 nats or argmax mismatch);
- no micro-batch passes the preflight;
- an arm cannot finish before the watchdog (time gate);
- any job fails;
- the watchdog expires;
- GPU temperature > 85 °C, sustained (operator check, as earlier windows);
- an integrity problem (a sealed-file hash mismatch, a diag guard bypass).

**Restoration and verification (each window).**
- `window_close.sh` restarts the original 7B vLLM launch.
- Then verify independently:
  - `/health` 200;
  - `/v1/models` lists Qwen2.5-7B-Instruct;
  - a test chat completion;
  - ~20 GB GPU memory in use;
  - the original process running.
- Record the downtime in DECISIONS.

**Before each window:**
- the node has no git checkout, so copy the code, plans and data with `scp` / `rsync`;
- the `# requires:` lines are checked by `p4g_window_local.sh`.
**After W1:** copy `ckpt/pt/n9/*/run_summary.json` to `results/pt_runs/n9/train/<arm>/`.
**After W3:** copy `runs/n9_score/**` to `results/pt_runs/n9/`.

**Replication** (3 seeds × E1, E1w, E2) only if the pilot is GO, under separate approval: about 2.4 GPU-h more training, plus 2 inference windows.
