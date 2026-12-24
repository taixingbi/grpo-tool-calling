# Phase 4-F — GPU execution

All GPU work ran on **gpu-node-1** only. gpu-node-2 was never contacted.

The shared 7B vLLM service (about 20 GB) was stopped only inside two bounded windows (procedure from D-048), using `scripts/p3_window_local.sh`:

- **Before each window:** read-only preflight, plan copy to the node, sha256 and job-count verification, and a check of every `# requires:` path on the node.
- **During:** a watchdog and an EXIT-trap restore.
- **After:** a health check, `/v1/models`, a test inference and a GPU-memory check.

| Window | Purpose | Plan jobs | Workstation jobs | All rc = 0 | Wall (local) | vLLM downtime | Restore checks |
|---|---|---:|---:|:-:|---:|---:|---|
| w1 (11:43–13:20Z) | 4 SFT runs (T1, T2, T3, T3s43); BFCL ST dev; dev evals of the candidates + E2/s20w | 14 | 25 | ✓ | 5,816 s | **5,812 s** | health 200 in 55 s; test inference "4"; 15 MiB before restore |
| w2 (13:22–14:28Z) | Confirmatory: 7 models × (BFCL ST holdout, env confirm ×2 formats, GSM-T confirm, general, BFCL MT odd) | 14 | 35 | ✓ | 3,923 s | **3,920 s** | health 200 in 55 s; `/v1/models` serves Qwen2.5-7B-Instruct, max_model_len 4096; test inference "4"; GPU 20,205 MiB after |
| **Total** | | 28 | 60 | | | **9,732 s (2.70 h)** | |

Notes on the windows:

- Plan checksums verified on the node:
  - w1: `c7faa3fe…`, 14 required files;
  - w2: `3505e294a6af14bb`, 9 required files.
- **w1 SFT runs:** training took 1,007–1,091 s per run, at 16.8–18.2 s/step. Peak reserved GPU memory was 13.5–14.7 GB. Reload checks: adapter max-abs diff 0.0, argmax agreement ≥ 0.987.
- **w1 BFCL ST dev:** under 3 min per model.
- **w2 timing:**
  - BFCL ST holdout (offline vLLM): 162–190 s per model;
  - serve windows: 261 s (base) to 553 s (gs030). Models that loop on BFCL MT (s20w, gs030) take longest.
- No watchdog trip, failed restore or skipped model occurred. Existing checkpoints were preserved, and the new ones are under `ckpt/p4f/` on the node.
- No script used by a running window was modified during that window.
- After w1, one argument-order error in the comparison script's `--pairs` input was fixed on CPU. It touched no GPU artifacts.
