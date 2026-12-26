# Prediction coverage (D-094)

Status per (model, benchmark, protocol). Items covered / needed.

## primary_utrb_v1

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| random_prior | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| keyword | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| bm25 | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| bge_m3 | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| supervised_lr | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| supervised_lr_emb | COMPLETE (2840 / 2840) | COMPLETE (argmax score) (2105 / 2105) |
| p1e_hybrid | MISSING (0 / 2840) | MISSING (0 / 2105) |
| qwen15_base | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| qwen7b_base | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_orig | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_orig_s43 | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_orig_s44 | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_orig | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_orig_s43 | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_orig_s44 | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_then_grpo | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_filtered | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_extended | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_ctrl | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_hn | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_hn_merged | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| sft_cur | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_uni | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_dyn | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| grpo_anc | COMPLETE (2840 / 2840) | COMPLETE (2105 / 2105) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 2840) | DERIVABLE (CPU, from components) (0 / 2105) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 2840) | DERIVABLE (CPU, from components) (0 / 2105) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 2840) | DERIVABLE (CPU, from components) (0 / 2105) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 2840) | DERIVABLE (CPU, from components) (0 / 2105) |
| kimi_k31 | COMPLETE (2840 / 2840) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 2105) |
| n9_e1 | NOT TRAINED (0 / 2840) | NOT TRAINED (0 / 2105) |
| n9_e1w | NOT TRAINED (0 / 2840) | NOT TRAINED (0 / 2105) |
| n9_e2 | NOT TRAINED (0 / 2840) | NOT TRAINED (0 / 2105) |
| n9_e3 | NOT TRAINED (0 / 2840) | NOT TRAINED (0 / 2105) |

## pt_test|R_name

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| random_prior | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| keyword | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| bm25 | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| bge_m3 | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| supervised_lr | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| supervised_lr_emb | MISSING (CPU-runnable) (0 / 2400) | DERIVABLE (CPU, argmax score) (0 / 1714) |
| p1e_hybrid | MISSING (0 / 2400) | MISSING (0 / 1714) |
| qwen15_base | COMPLETE (2400 / 2400) | COMPLETE (1714 / 1714) |
| qwen7b_base | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| sft_orig | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| sft_orig_s43 | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| sft_orig_s44 | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| grpo_orig | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| grpo_orig_s43 | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| grpo_orig_s44 | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| sft_then_grpo | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| grpo_filtered | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| grpo_extended | COMPLETE (2400 / 2400) | MISSING (0 / 1714) |
| sft_ctrl | MISSING (0 / 2400) | MISSING (0 / 1714) |
| sft_hn | MISSING (0 / 2400) | MISSING (0 / 1714) |
| sft_hn_merged | MISSING (0 / 2400) | MISSING (0 / 1714) |
| sft_cur | MISSING (0 / 2400) | MISSING (0 / 1714) |
| grpo_uni | MISSING (0 / 2400) | MISSING (0 / 1714) |
| grpo_dyn | MISSING (0 / 2400) | MISSING (0 / 1714) |
| grpo_anc | MISSING (0 / 2400) | MISSING (0 / 1714) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 2400) | DERIVABLE (CPU, from components) (0 / 1714) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 2400) | DERIVABLE (CPU, from components) (0 / 1714) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 2400) | DERIVABLE (CPU, from components) (0 / 1714) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 2400) | DERIVABLE (CPU, from components) (0 / 1714) |
| kimi_k31 | MISSING (0 / 2400) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 1714) |
| n9_e1 | NOT TRAINED (0 / 2400) | NOT TRAINED (0 / 1714) |
| n9_e1w | NOT TRAINED (0 / 2400) | NOT TRAINED (0 / 1714) |
| n9_e2 | NOT TRAINED (0 / 2400) | NOT TRAINED (0 / 1714) |
| n9_e3 | NOT TRAINED (0 / 2400) | NOT TRAINED (0 / 1714) |

## pt_confirm_r1|R_name

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| random_prior | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| keyword | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| bm25 | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| bge_m3 | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| supervised_lr | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| supervised_lr_emb | MISSING (CPU-runnable) (0 / 1688) | DERIVABLE (CPU, argmax score) (0 / 1244) |
| p1e_hybrid | MISSING (0 / 1688) | MISSING (0 / 1244) |
| qwen15_base | COMPLETE (1688 / 1688) | COMPLETE (1244 / 1244) |
| qwen7b_base | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| sft_orig | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| sft_orig_s43 | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| sft_orig_s44 | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| grpo_orig | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| grpo_orig_s43 | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| grpo_orig_s44 | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| sft_then_grpo | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| grpo_filtered | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| grpo_extended | COMPLETE (1688 / 1688) | MISSING (0 / 1244) |
| sft_ctrl | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| sft_hn | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| sft_hn_merged | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| sft_cur | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| grpo_uni | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| grpo_dyn | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| grpo_anc | PARTIALLY COMPLETE (300 / 1688) | MISSING (0 / 1244) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 1688) | DERIVABLE (CPU, from components) (0 / 1244) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 1688) | DERIVABLE (CPU, from components) (0 / 1244) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 1688) | DERIVABLE (CPU, from components) (0 / 1244) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 1688) | DERIVABLE (CPU, from components) (0 / 1244) |
| kimi_k31 | COMPLETE (1688 / 1688) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 1244) |
| n9_e1 | NOT TRAINED (0 / 1688) | NOT TRAINED (0 / 1244) |
| n9_e1w | NOT TRAINED (0 / 1688) | NOT TRAINED (0 / 1244) |
| n9_e2 | NOT TRAINED (0 / 1688) | NOT TRAINED (0 / 1244) |
| n9_e3 | NOT TRAINED (0 / 1688) | NOT TRAINED (0 / 1244) |

## pt_f_scale|R_name

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| random_prior | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| keyword | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| bm25 | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| bge_m3 | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| supervised_lr | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| supervised_lr_emb | INCOMPATIBLE PROTOCOL (0 / 1500) | DERIVABLE (CPU, argmax score) (0 / 1050) |
| p1e_hybrid | MISSING (0 / 1500) | MISSING (0 / 1050) |
| qwen15_base | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| qwen7b_base | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| sft_orig | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| sft_orig_s43 | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| sft_orig_s44 | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| grpo_orig | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| grpo_orig_s43 | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| grpo_orig_s44 | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| sft_then_grpo | COMPLETE (1500 / 1500) | MISSING (0 / 1050) |
| grpo_filtered | MISSING (0 / 1500) | MISSING (0 / 1050) |
| grpo_extended | MISSING (0 / 1500) | MISSING (0 / 1050) |
| sft_ctrl | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| sft_hn | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| sft_hn_merged | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| sft_cur | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| grpo_uni | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| grpo_dyn | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| grpo_anc | PARTIALLY COMPLETE (600 / 1500) | MISSING (0 / 1050) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 1500) | DERIVABLE (CPU, from components) (0 / 1050) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 1500) | DERIVABLE (CPU, from components) (0 / 1050) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 1500) | DERIVABLE (CPU, from components) (0 / 1050) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 1500) | DERIVABLE (CPU, from components) (0 / 1050) |
| kimi_k31 | COMPLETE (1500 / 1500) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 1050) |
| n9_e1 | NOT TRAINED (0 / 1500) | NOT TRAINED (0 / 1050) |
| n9_e1w | NOT TRAINED (0 / 1500) | NOT TRAINED (0 / 1050) |
| n9_e2 | NOT TRAINED (0 / 1500) | NOT TRAINED (0 / 1050) |
| n9_e3 | NOT TRAINED (0 / 1500) | NOT TRAINED (0 / 1050) |

## baseline_confirm|R_name

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| random_prior | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| keyword | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bm25 | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bge_m3 | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr_emb | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| p1e_hybrid | MISSING (0 / 5600) | MISSING (0 / 4002) |
| qwen15_base | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| qwen7b_base | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| sft_orig | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| sft_orig_s43 | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| sft_orig_s44 | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| grpo_orig | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| grpo_orig_s43 | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| grpo_orig_s44 | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| sft_then_grpo | PARTIALLY COMPLETE (1500 / 5600) | MISSING (0 / 4002) |
| grpo_filtered | MISSING (0 / 5600) | MISSING (0 / 4002) |
| grpo_extended | MISSING (0 / 5600) | MISSING (0 / 4002) |
| sft_ctrl | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| sft_hn | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| sft_hn_merged | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| sft_cur | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| grpo_uni | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| grpo_dyn | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| grpo_anc | PARTIALLY COMPLETE (600 / 5600) | MISSING (0 / 4002) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| kimi_k31 | PARTIALLY COMPLETE (1500 / 5600) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 4002) |
| n9_e1 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e1w | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e2 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e3 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |

## baseline_confirm|P1-B zero

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| random_prior | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| keyword | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bm25 | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bge_m3 | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr_emb | INCOMPATIBLE PROTOCOL (0 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| p1e_hybrid | MISSING (0 / 5600) | MISSING (0 / 4002) |
| qwen15_base | PARTIALLY COMPLETE (600 / 5600) | PARTIALLY COMPLETE (413 / 4002) |
| qwen7b_base | COMPLETE (5600 / 5600) | MISSING (0 / 4002) |
| sft_orig | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_orig_s43 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_orig_s44 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig_s43 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig_s44 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_then_grpo | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_filtered | MISSING (0 / 5600) | MISSING (0 / 4002) |
| grpo_extended | MISSING (0 / 5600) | MISSING (0 / 4002) |
| sft_ctrl | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_hn | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_hn_merged | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_cur | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_uni | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_dyn | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_anc | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| kimi_k31 | COMPLETE (5600 / 5600) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 4002) |
| n9_e1 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e1w | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e2 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e3 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |

## baseline_confirm|P1-B

| Model | Joint routing | Forced choice |
|---|---|---|
| random_uniform | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| random_prior | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| keyword | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bm25 | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| bge_m3 | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| supervised_lr_emb | COMPLETE (5600 / 5600) | DERIVABLE (CPU, argmax score) (0 / 4002) |
| p1e_hybrid | MISSING (0 / 5600) | MISSING (0 / 4002) |
| qwen15_base | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| qwen7b_base | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_orig | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_orig_s43 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_orig_s44 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig_s43 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_orig_s44 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_then_grpo | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_filtered | MISSING (0 / 5600) | MISSING (0 / 4002) |
| grpo_extended | MISSING (0 / 5600) | MISSING (0 / 4002) |
| sft_ctrl | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_hn | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_hn_merged | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| sft_cur | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_uni | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_dyn | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| grpo_anc | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (0 / 4002) |
| cal_sft_orig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| cal_sft_hn | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_anc | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| router_hn_sftorig | DERIVABLE (CPU, from components) (0 / 5600) | DERIVABLE (CPU, from components) (0 / 4002) |
| kimi_k31 | INCOMPATIBLE PROTOCOL (0 / 5600) | INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock) (0 / 4002) |
| n9_e1 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e1w | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e2 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |
| n9_e3 | NOT TRAINED (0 / 5600) | NOT TRAINED (0 / 4002) |

