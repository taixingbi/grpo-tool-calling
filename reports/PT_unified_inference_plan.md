# Paper 1 — Minimum missing-inference plan (prepared, NOT approved, NOT run)

**Decision:** D-093.

**Plan files:** `scripts/gpu/plans/utrb_w1.plan` and `utrb_w1_jobs.txt`. All figures below are estimates from earlier windows; they are not measurements.

## 1. Local models: one window on gpu-node-1 (never gpu-node-2)

| Item | Estimate | Basis |
|---|---|---|
| Models | SFT s43 / s44, GRPO s43 / s44, extended GRPO C300, original GRPO C150 (forced only) on the base; SFT → GRPO D050 and filtered GRPO D2050 on `sft_sel_merged` | coverage audit |
| Requests | 39,000 required: 7 × (3,000 joint + 2,250 forced) + 2,250. Plus 6,720 optional N2-dev rows for calibration. | — |
| Throughput | ~25 requests/s with 48 workers | N7-B: 42.6k requests in 28 min including two server phases |
| Wall time | 26 min required (31 min with dev) + 2 server starts (~30 s each) + window open / close (~3 min) | N7-B logs |
| **Shared 7B downtime** | **≈ 31–37 min** (watchdog 45 min; drop the dev jobs to stay near 30 min) | — |
| GPU memory | ≈ 21–22 GB peak (vLLM at 0.85 of 24 GB, LoRA rank 16, ≤ 4 resident adapters) | N7-B: 21,955 MiB |
| GPU-hours | ≈ 0.6 | — |
| Checkpoint loading | 2 vLLM starts; adapters load on first use (CPU LoRA cache 16) | — |
| Number of windows | **1** | — |

**Procedure:**
- **Before the window:** copy the plan and jobs to the node and verify that every `# requires:` file is present. Check the adapter sha256 values against `registry/models.json`.
- **Safe stops** (as N7-B):
  - any failed job aborts the plan and the EXIT trap restores the service;
  - the watchdog fires at 45 min;
  - any integrity mismatch stops the window.
- **Restoration and verification:** `/health` 200, `/v1/models` lists Qwen2.5-7B-Instruct, a test completion succeeds, ~20 GB in use, the original process is running, and the downtime is recorded.

## 2. Qwen2.5-7B: on the shared service (no downtime)

- **Load:** 5,250 requests (3,000 joint + 2,250 forced; + 960 dev optional) at about 17.6 requests/s with 16 workers (the PT-F4 measurement), so **≈ 5–6 min**.
- **No downtime,** but it loads the service other users share. Run it off-peak, with approval.
- **Forced choice** uses the service's structured-outputs support, as the 1.5B runs do.
- **Caveat:** the shared service's model revision is not pinned by this project; record `/v1/models` at run time.

## 3. Kimi K3.1 via the existing bedrock-runtime integration (paid; needs explicit approval)

| Item | Estimate |
|---|---|
| Requests | 3,000 (the N2 eval file; 2,840 if restricted to UTRB-v1), joint routing only, R_name prompt (`prompt_mode: R_name`, as the PT-R1 / scale runs) |
| Input tokens | ≈ 2.9 M (from the scale run's per-K means: about 320 at K = 5 to about 2,200 at K = 100) |
| Output tokens | ≈ 0.44 M (about 96–206 per item, including reasoning) |
| **Expected cost** | **≈ $19** (≈ $18 for 2,840 items): $0.0029–0.0035 per item at K = 5, rising to $0.0121–0.0124 at K = 100 |
| Rate limits | 120 requests/min; concurrency 4; about 10% throttled retries in the scale run |
| Execution time | ≈ 26–30 min at about 1.9 requests/s |
| Reuse | PT-R1 confirm (1,688; $5.31) and scale (1,500; $9.59) are COMPLETE and are **not repeated**. The Baseline-confirm run ($25.10) is P1-B protocol and is not reusable for R_name. |

**About the cost figure:** **it is an estimate, not billing.**
- It uses the AWS Price List entry for "Kimi K3" (USE1 standard; K3.1 is not listed, re-checked 2026-12-25): $3.30 / M input, $4.125 / M cache write, $16.50 / M output.
- It assumes every prompt token is billed at the cache-write price.
- Actual billing may differ, and no new paid call has been made.

## 4. CPU-only (workstation)

These are the bge-m3 embedding router, the supervised LR (embedding features) and the P1-E4 hybrid on UTRB-v1.
- **What they need:** bge-m3 embeddings of the 920 N2 dev and eval requests (tool embeddings already exist), which is minutes on CPU.
- **Why not run yet:** the bge-m3 weights must be downloaded (about 2.3 GB) unless cached.
- **Also not run yet:** the P1-E hybrid also needs the 1.5B / 7B fallback outputs from steps 1–2.

## Order and approvals

1. **First,** with approval: the local window (§1) and the 7B run (§2). This completes every local model's primary cells, including 3-seed SFT / GRPO rows.
2. **Separately,** a paid-request approval for Kimi (§3, ≈ $19 estimated).
3. **Then:** freeze the method list, protocols and analysis code (UTRB-v1 table v1).
4. **Only after the freeze,** with a separate approval: evaluate the frozen method set once on confirm2, with 609 eligible requests and p034485 excluded.
