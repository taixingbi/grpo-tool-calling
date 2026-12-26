# Paper 1 — Unified dataset inventory

**Decision:** D-093.

**Source:** `results/UTRB_inventory.json`, produced by `paper1-post-training/benchmark/utrb_audit.py`. All counts are measured, not taken from earlier reports.

## Evaluation datasets

| Dataset | File | Reported | Rows (verified) | Independent requests | Variants per request | Labels (rows) | K |
|---|---|---:|---:|---:|---|---|---|
| Original Baseline confirm | `paper1/bench/confirm.jsonl` | 5,600 | **5,600** | **4,400** | 4,100 × 1; 300 × 5 (scale track) | 4,002 tool / 1,598 NO_CALL | 1–100 (2,905 at K = 10) |
| Original Paper 1 test | `pt/test.jsonl` | 2,400 | **2,400** | 2,400 | 1 | 1,714 / 686 | 1–10 (2,003 at K = 10) |
| Paper 1 R1 (replication confirm) | `pt/confirm.jsonl` | 1,688 | **1,688** | 1,688 | 1 | 1,244 / 444 | 1–10 (1,601 at K = 10) |
| Historical candidate-scale | `pt/f_scale.jsonl` | 1,500 | **1,500** | **300** | 5 (K 5–100) | 1,050 / 450 | 5, 10, 20, 50, 100 |
| N2 evaluation | `pt/n2/eval.jsonl` | 3,000 | **3,000** | **600** | 5 | 2,250 / 750 | 5–100 |
| N9 diagnostic | `pt/n9/diag.jsonl` | 5,940 | **5,940** | **396** | 15 (5 K × 3 densities) | 5,940 / 0 | 5–100 |
| Confirm2 | `pt/n8/confirm2.jsonl` | 3,050 | **3,050** | **610** | 5 | 1,525 / 1,525 | 5–100 |

**Every reported row count is correct, but rows are not independent observations:**
- **Candidate-scale is not separate data:** it is **byte-identical to the Baseline confirm's scale track** (the same 1,500 item ids and content; 300 shared requests).
- **The N2-phase "final" sets are subsets:**
  - `n2/final_confirm_hard` (300) is the PT-R1 hard track.
  - `n2/final_scale_k50_100` (600) is the K = 50 / 100 part of the scale set.
- **Independent total:** 10,094 requests across the seven evaluation sets. That is 4,400 + 2,400 + 1,688 + 600 + 396 + 610; the scale set adds none. No other pair of evaluation sets shares a request by pid or by template.

## Composition

| Dataset | Tracks (rows) | Gold group | Golds in N2 held-out families | Distractor density (mean / ≥ 5) | Flagged ambiguous | Sources and licences |
|---|---|---|---:|---|---:|---|
| Baseline confirm | seen 1,000, unseen tool 1,000, unseen family 1,500, hard 600, scale 1,500 | seen 1,571, unseen 1,550, not in registry 873 | 591 | 2.46 / 21% | — | xlam60k, xlam-irrelevance, When2Call (train / test), BFCL v4 subsets, 300 project-generated environment tasks; CC BY 4.0 4,612, Apache 2.0 688, project 300 |
| PT test | seen 500, unseen 600, NO_CALL 500, family 400, hard 400 | seen 723, test-unseen 802 | 340 | 0.24 / 0.5% | — | xlam / When2Call / BFCL / glaive; CC BY 4.0 2,156, Apache 2.0 244 |
| PT-R1 confirm | seen 400, unseen 500, NO_CALL 400, hard 300, family 88 | seen 553, test-unseen 650 | 245 | 0.20 / 0.6% | — | CC BY 4.0 1,611, Apache 2.0 77 |
| Scale set | scale 1,500 | seen 525, unseen 525 | 180 | 4.84 / 37% | — | CC BY 4.0 1,495, Apache 2.0 5 |
| N2 eval | seen 750, unseen 750, unseen family 750, NO_CALL 750 | seen 1,500 (incl. families), test-unseen 750 | 750 | 6.25 / 38% | 485 | CC BY 4.0 2,980, Apache 2.0 20 |
| N9 diag | seen 5,940 | seen | 0 | 5.67 / 40% | 2,163 | xlam60k, CC BY 4.0 |
| Confirm2 | seen 690, unseen 795, unseen family 40, NO_CALL 1,525 | seen 690, unseen 835 | 330 | 1.81 / 10% | 207 | CC BY 4.0 3,040, Apache 2.0 10 |

## Formats, scoring and exposure

| Dataset | Prompt / output | Scoring | Previous evaluation exposure |
|---|---|---|---|
| Baseline confirm | P1-B zero-shot (`routing/llm.py`, Tool IDs) for the Baseline routers, 7B and Kimi; R_name for the scale track (PT-F) | joint routing (routing/core outcomes) | Sealed Baseline test, evaluated repeatedly during the Baseline phase and again in D-081 / D-082 |
| PT test | R_name; joint (+ forced for base) | joint | Sealed test (D-076); position / curve / regression analyses (PT-R) |
| PT-R1 confirm | R_name | joint | Replication confirm (D-079); Kimi (D-082); N3 / N4 hard subset |
| Scale set | R_name (PT-F) / P1-B (Baseline) | joint, by K | D-083 (Kimi, SFT, GRPO, 7B); N3 / N4 K = 50 / 100 subset |
| N2 eval | R_name; joint (N3 / N4) and forced (N7-B) | joint, forced | Inspected since D-086 (N3, N4, N7-B, N7-E) |
| N9 diag | R_name | (prepared) forced, teacher-forced scores | **never evaluated**; sealed until an N9 freeze |
| Confirm2 | R_name | (prepared) | **never evaluated**; sealed (`PT_N8_CONFIRM_APPROVED`) |

**Training overlap:** per model and dataset, see [PT_unified_contamination_audit.md](PT_unified_contamination_audit.md).
