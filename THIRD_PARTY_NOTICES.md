# Third-party data notices

This repository's code is the project's own. A few tracked artifacts contain short excerpts of public
datasets, redistributed under their licenses. **Changes:** rows were sampled and reduced to the fields
shown (query, tool names, target); nothing else was altered.

| Artifact | Source dataset | License | Attribution |
|---|---|---|---|
| `results/P2_manual_review_sample.jsonl` (15 rows, `pool: xlam`) | Salesforce/xlam-function-calling-60k @26d14eb | CC BY 4.0 | Liu et al., *APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets* (2024). The dataset's access terms ask users to follow the license and cite APIGen; released for research purposes |
| `results/P2_manual_review_sample.jsonl` (15 rows, `pool: xlam_irrelevance`) | MadeAgents/xlam-irrelevance-7.5k @34323bf | CC BY 4.0 | MadeAgents (Hammer project), derived from xLAM-60k (above) |
| `results/P2_manual_review_sample.jsonl` (30 rows, `pool: when2call`) | nvidia/When2Call @0582f77 | CC BY 4.0 | Ross et al., *When2Call: When (not) to Call Tools* (NVIDIA, 2025) |
| `results/P2_manual_review_sample.jsonl` (30 rows, `pool: glaive_notool`) | glaiveai/glaive-function-calling-v2 @e7f4b64 | Apache 2.0 | Glaive AI |
| `results/p2_runs/w*/p2_*_train.run_summary.json` (4 validation generations each, with the source row's target call) | xLAM-60k / When2Call (above) | CC BY 4.0 | as above |
| BFCL prompts/answers quoted in reports, `results/P1_*`, `results/p1_runs/`, `results/p2_runs/` | ShishirPatil/gorilla (BFCL v4) @6ea5797 | Apache 2.0 | Patil et al., *Berkeley Function Calling Leaderboard* |
| General-capability suite outputs (if tracked) | openai/gsm8k, google-research-datasets/nq_open, google/IFEval | MIT, CC BY-SA 3.0, Apache 2.0 | Cobbe et al. 2021; Kwiatkowski et al. 2019 / Lee et al. 2019; Zhou et al. 2023 |

The full licenses are at https://creativecommons.org/licenses/by/4.0/legalcode, https://www.apache.org/licenses/LICENSE-2.0 and
https://creativecommons.org/licenses/by-sa/3.0/legalcode.

**Policy from Phase 4 on:** no new artifact with raw rows of third-party training datasets is committed. `scripts/check_artifacts.py` checks staged files before each push. Environment tasks, traces and demonstrations are synthetic and the project's own.
