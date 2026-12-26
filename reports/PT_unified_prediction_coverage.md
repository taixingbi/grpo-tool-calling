# Paper 1 — Prediction coverage (complete after D-094)

**Sources:**
- `paper1-post-training/benchmark/registry/predictions.json` (every stored prediction file × dataset);
- `results/UTRB_coverage.json`;
- the full matrix, including the legacy benchmarks: `paper1-post-training/benchmark/tables/coverage_matrix.md`.

**Reuse rule (unchanged):** ids, candidate list, order and descriptions (the dataset sha256 recorded at run time), prompt, protocol, checkpoint and scoring must all match. `utrb_validate.py` enforces this on every file behind the tables (36 files pass).

## UTRB-v1 (2,840 items; forced choice on 2,105 tool items)

| Method | Joint routing | Forced choice | Source |
|---|---|---|---|
| Random (uniform, prior), keyword, BM25, bge-m3, supervised LR (both) | COMPLETE | COMPLETE (argmax score) | CPU, D-094 (`results/pt_runs/utrb_cpu/`) |
| P1-E4 hybrid | MISSING: components (1.5B native + NO_CALL prompt, 7B P1-E routing prompt) not on UTRB-v1 | MISSING | — |
| Qwen 1.5B base | COMPLETE | COMPLETE | N3 window; N7-B |
| Qwen 7B | COMPLETE | COMPLETE | shared service, D-094 |
| Original SFT s42 / s43 / s44 | COMPLETE | COMPLETE | N3 + N7-B (s42); D-094 window (s43, s44) |
| Original GRPO s42 / s43 / s44 | COMPLETE | COMPLETE | N3 (s42 joint) + D-094 (s42 forced; s43, s44) |
| SFT → GRPO, filtered GRPO, extended GRPO | COMPLETE | COMPLETE | D-094 window |
| Control / hard-negative / curriculum SFT, S-HN merged, uniform / dynamic / anchoring GRPO | COMPLETE | COMPLETE | N3 / N4 windows; N7-B |
| Calibrated original / hard-negative SFT; the two combined routers | DERIVED (components complete; N2-dev thresholds) | derived | CPU |
| Kimi K3.1 | COMPLETE (2,840 / 2,840; run 20261226T142833Z-380984) | **INCOMPATIBLE PROTOCOL**: no constrained decoding on Bedrock. Never reported as comparable. | bedrock-runtime |
| N9 E1 / E1w / E2 / E3 | NOT TRAINED | NOT TRAINED | — |

**Unsupported cells (explicit):**
- **Call AUROC** for Kimi (no log-probs), the CPU routers (scores are not call probabilities) and derived methods.
- **Kimi forced choice.**
- **The P1-E hybrid.**

**No CHECKPOINT UNAVAILABLE cells:** all 8 checkpoints needed in D-094 were present on gpu-node-1, and their sha256 values matched the registry before the window.

## Legacy benchmarks

These are unchanged from D-093 and appear in the matrix file.
- **Kimi:** its PT-R1 confirm and scale-set runs remain reusable on those items and were not repeated.
- **N-phase arms:** remain partial there (hard track 300, K = 50 / 100 subset 600). They are not needed: UTRB-v1 is the primary benchmark.
