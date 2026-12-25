# Paper 1 — Progress (replication session, 2026-12-25)

**Earlier progress report:** [PT_progress_report.md](PT_progress_report.md) (first cycle, D-073 to D-077).

## Timeline (UTC)

| Time | Event |
|---|---|
| ≈ 07:15 | Session start; integrity verification; confirm split; protocol |
| 07:55 | **Protocol committed before training** (`930bd35`, D-078) |
| 08:00–11:04 | **Window R1** on gpu-node-1 (see below) |
| 13:07 | R1 status inspected after the priority update; shared service verified independently |
| 13:09 | Frozen 7B evaluated on confirm through the restored shared service (inference only) |
| 13:10 | **Freeze r1** written; analysis run once |

**Window R1:**
- frozen-arm regression, confirm evaluation and probes;
- SFT seeds 43 / 44;
- GRPO-C seeds 43 / 44;
- SFT-P1200 / SFT-P2400.

## GPU window R1 (gpu-node-1 only; gpu-node-2 never contacted)

**Preflight:**
- health 200;
- GPU 20.2 GB held by the shared 7B;
- the plan checksum and 15 required files verified on the node.

**Training:** 7,502 s (2.08 GPU-h).

| Measure | Value |
|---|---|
| Peak reserved memory | 23.2 GB (SFT, the unchanged recipe) |
| Peak GPU memory (nvidia-smi) | 23.5 GB |
| Max temperature | 77 °C |
| Mean utilisation during SFT | 97% |

**Downtime of the shared Qwen2.5-7B service:** **11,058 s (3.07 h)**, from SIGTERM to health 200.

**Restore:**
- verified by the close script: `/v1/models` lists Qwen2.5-7B-Instruct; a test inference was answered; GPU 20.2 GB;
- verified again independently at 13:07 UTC: health 200, model listed, chat inference "OK".

### Incident: lost release signal

**What happened:**
- after the last workstation jobs (10:40 UTC), the driver's `ssh … touch release_r1grpo` did not succeed; no flag was created;
- the node's serve job therefore ran until its 1,800 s limit (rc 99);
- the plan, already at its last job, aborted, and the EXIT trap restored the service at 11:04 UTC;
- the driver's 20-minute wait for the restore expired 4 minutes before that, so it logged "health unknown".

**Impact:**
- about 23 extra minutes of downtime;
- no data loss: all outputs had been collected and sealed.

**Fix suggested for the driver:** retry the release command and log failures. Not changed in this session.

## Deviations

- **Window R2 not run** (Granite M0–M3, GRPO 300 → 500, K-scaling), by the research-priority update (D-079).
- **The fix after the freeze** (`pt_r_analyze.py`, position function only; track names carry a `:variant` suffix):
  - it is applied after `PT_R_freeze_r1.json`, so the frozen code hash differs from the final file;
  - it changes no selection, comparison or sealed data.
- **Arm D has one seed;** SFT-P1200 / SFT-P2400 and C-ext have one seed.
- **The Granite CPU dry run was stopped** before finishing, to free node CPU and RAM before R1.

## Tests

`pytest tests`: 212 passed, 5 skipped before the window. Re-run before each push.
