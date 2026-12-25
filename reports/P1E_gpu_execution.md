# P1-E — GPU execution record

**Policy:**
- **Nodes:** gpu-node-1 only. gpu-node-2 was never contacted.
- **No training** of any kind. No checkpoint was read for training or modified.
- **No paid API.**

**Shared Qwen2.5-7B service:**
- stopped once, inside one verified window;
- otherwise used read-only, at reduced concurrency.

## 1. Window p1e_w1 (frozen Qwen2.5-1.5B-Instruct + bge-m3 embeddings)

| Step | Time (UTC, 2026-12-25) | Detail |
|---|---|---|
| Smoke tests before the window | before 00:16 | every condition and suite exercised on the *running* 7B service (≈ 100 requests), so no untested code ran in the window |
| Inputs copied to the node | 00:12 | embedding input file; plan copied by the driver |
| Preflight (read-only) | 00:16:22 | health 200, 0 running / 0 waiting requests, GPU 20,641 MiB, 0% |
| Plan checks | 00:16:23 | required-file check present and passed (3 files); plan checksum verified (`8551f9e8…`); job count verified |
| Service stopped | 00:16:24 | SIGTERM to the verified listener; GPU 15 MiB; watchdog armed (forced restore at 03:06) |
| bge-m3 embedding job | 00:16:26–00:16:37 | 3,665 texts, 2.6 s compute; peak 3.7 GB |
| 1.5B served (vLLM 0.17.1, bf16, 0.85 memory cap) | 00:17:00–00:52:48 | 2,172 s; peak 21.5 GB; mean GPU utilisation 91% |
| Service restored | 00:52:57–00:53:22 | original launch line; health 200 after 25 s |
| **Downtime** | | **2,218 s** (SIGTERM → health 200) |

**Workstation jobs** (all rc = 0, in order):

| Job | Rows | Wall (s) |
|---|---:|---:|
| main (7 conditions × 3,145 items) | 22,015 | 589 |
| position rotations (routing, native) | 12,480 | 367 |
| position-neutral rotations | 4,800 | 96 |
| BM25 retrieval subsets | 17,288 | 316 |
| scale (K = 5–100) | 3,000 | 271 |
| single-stream latency | 480 | 138 |
| P1-B regression | 1,200 | 36 |
| embedding fetch + retrieval-set build (CPU) | — | 5 |
| bge-m3 retrieval subsets | 17,288 | 323 |

Each row is two requests (greedy + forced choice), except in the latency suite.

**Restore verification:**
- **By the window script:** `/v1/models` serves `Qwen/Qwen2.5-7B-Instruct` with max_model_len 4096; GPU 20,205 MiB; test inference answered "4".
- **Independently, by a separate check afterwards:** health 200, model listed, completion returned, GPU 20,205 MiB / 0%.

**Compared with the previous Paper 1 window (w1b):** this plan carried a `# requires:` line and the required-file check ran. No script used by the window was modified while it ran.

## 2. Shared 7B service, read-only (no downtime)

| Run | Time (UTC) | Concurrency | Requests | Wall (s) |
|---|---|---:|---:|---:|
| main (core, provisional, ambiguous, cross-domain) | 00:55–01:00 | 6 | 3,145 | 286 |
| BM25 retrieval subsets | 01:00–01:09 | 6 | 8,644 | 516 |
| scale (K = 5–100; none exceeded the 4,096 context) | 01:09–01:15 | 6 | 1,500 | 350 |
| single-stream latency | 01:15–01:16 | 1 | 240 | 85 |
| position rotations (descriptive) | 01:16–01:24 | 6 | 4,800 (480 items × 10 rotations) | 446 |

**Load:**
- **Total:** ≈ 28 minutes at 6 concurrent requests. The service showed 100% utilisation during the runs.
- **Mitigation:** concurrency was kept below the 8 workers used in P1-C. No forced-choice requests were sent to the 7B.

## 3. Node CPU job (no GPU)

| Item | Detail |
|---|---|
| Measurement | bge-m3 single-query latency on the node CPU, `CUDA_VISIBLE_DEVICES=""`, 4 threads, 100 queries |
| Duration | about 1 minute |
| Effect on the GPU | none |

## 4. Totals for P1-E

| Item | Value |
|---|---|
| Windows | 1 (0 aborted) |
| Shared-service downtime | **2,218 s** (37 min) |
| 1.5B GPU time | 2,172 s serving + 11 s embedding |
| 7B read-only use | ≈ 1,680 s of client wall time at ≤ 6 concurrent requests |
| Training runs | 0 |
| Checkpoints modified | 0 |
| gpu-node-2 contacts | 0 |

**Paper 1 cumulative downtime:** 398 s (P1 w1, aborted) + 2,713 s (P1 w1b) + 2,218 s (P1-E w1) = **5,329 s**.
