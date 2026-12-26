# Paper 1 — Unified model registry

**Decision:** D-093.

**Machine-readable:** `paper1-post-training/benchmark/registry/models.json`, produced by `utrb_registry.py`.

**Hashes.** The sha256 values are the adapter or merged-weight hashes logged on gpu-node-1 when each checkpoint was last served (`results/pt_runs/*/serve_*`, `data/manifests/derived/pt_n7b.json`).

**D-094 update:** before the D-094 window, the sha256 values of the 8 checkpoints evaluated in it were recomputed on the node, and all matched: SFT s43 / s44, GRPO s43 / s44, extended GRPO, original GRPO, SFT → GRPO, filtered GRPO, plus the merged SFT base 5f39957f…. The N3 / N4 checkpoints were verified before N7-B (D-090).

## Methods

| Id | Method | Checkpoint (gpu-node-1) | sha256 (prefix) | Training data | Seed | Served as | Availability |
|---|---|---|---|---|---|---|---|
| random_uniform / random_prior | Random routers (P1-B; seed 0; prior from Baseline train) | — | — | — | 0 | — | CPU (evaluated D-094) |
| keyword | Keyword overlap (P1-B) | — | — | none | — | keyword | CPU (evaluated D-094) |
| bm25 | BM25 lexical routing (P1-B) | — | — | none (registry document frequencies) | — | bm25 | CPU (evaluated D-094) |
| bge_m3 | bge-m3 embedding routing (P1-B) | revision 5617a9f6 | — | none (BAAI/bge-m3) | — | embedding | CPU (evaluated D-094; request embeddings on CPU) |
| supervised_lr / supervised_lr_emb | Supervised two-stage LR (lexical / + bge-m3) | — | — | Baseline train | — | supervised_lr(_emb) | CPU (refit reproduces P1-C 5,600 / 5,600; evaluated D-094) |
| p1e_hybrid | P1-E4 hybrid: BM25 → confidence gate → LLM fallback (D-070) | — | — | none | — | — | MISSING on UTRB-v1 (components not available) |
| qwen15_base | Qwen2.5-1.5B-Instruct | hub @989aa79 | — | — | — | base / n3sft / n7sft / fbase | available |
| qwen7b_base | Qwen2.5-7B-Instruct | shared vLLM service | — | — | — | Qwen/Qwen2.5-7B-Instruct | shared service (no downtime) |
| sft_orig | Original SFT | ckpt/pt/sft/selected | 11ff784a2bc15a93 | PT train_sft | 42 | sftsel / sftconv / sft42 | recorded |
| sft_orig_s43 / _s44 | Original SFT seeds | ckpt/pt/r/sft_s4{3,4}/trainer/checkpoint-500 | 161ce7eb… / 48049242… | PT train_sft | 43 / 44 | s43_500 / s44_500 | recorded |
| grpo_orig | Original GRPO from base (C, step 150) | ckpt/pt/grpoC/step150 | 0f0b0a6b374bf43f | PT train_grpo | 42 | gC150 / grpoconv / g42 | recorded |
| grpo_orig_s43 / _s44 | GRPO seeds (step 150) | ckpt/pt/r/grpoC_s4{3,4}/step150 | 66f739b3… / b74bad88… | PT train_grpo | 43 / 44 | g43_150 / g44_150 | recorded |
| sft_then_grpo | SFT → GRPO (D, step 50) | ckpt/pt/grpoD/step050 on ckpt/pt/sft_sel_merged | 3e7de2428e4a8a46 | PT train_sft + train_grpo | 42 | gD050 | recorded |
| grpo_filtered | Filtered GRPO (D2, step 50) | ckpt/pt/grpoD2/step050 on sft_sel_merged | d0fa14d0fb894119 | PT train_sft + filtered train_grpo | 42 | gD2050 | recorded |
| grpo_extended | Extended GRPO (C, step 300) | ckpt/pt/grpoC/step300 | 9da0e56c3d321d3a | PT train_grpo | 42 | gC300 | recorded |
| sft_ctrl | Matched-control SFT | ckpt/pt/n3/ctrl/trainer/checkpoint-248 | e147b935a2607c17 | N2 train_ctrl | 42 | ctrl248 | recorded |
| sft_hn | Hard-negative SFT | ckpt/pt/n3/hn/trainer/checkpoint-248 | ac1bb4e35b4838d4 | N2 train_hn | 42 | hn248 | recorded |
| sft_hn_merged | S-HN merged (GRPO start) | ckpt/pt/n3/hn_merged | 65a013ebd61d0947 | N2 train_hn | 42 | n4grpo / n7grpo | recorded |
| sft_cur | Curriculum SFT | ckpt/pt/n3/cur/trainer/checkpoint-186 | eb3c86111a8055f3 | N2 train_hn_cur | 42 | cur186 | recorded |
| grpo_uni | Uniform GRPO (step 25) | ckpt/pt/n4g/uni/step025 | 29cd0b94cb8b2e37 | N2 train_hn + grpo_pool_hn | 42 | uni025 | recorded |
| grpo_dyn | Dynamic-sampling GRPO (step 50) | ckpt/pt/n4g/dyn/step050 | a4ed882328c62109 | as above | 42 | dyn050 | recorded |
| grpo_anc | Label-anchoring GRPO (step 25) | ckpt/pt/n4g/anchor/step025 | 39b99875fc20f4bb | as above | 42 | anc025 | recorded |
| cal_sft_orig | Calibrated original SFT | = sft_orig | | | 42 | — | derived (N2-dev threshold) |
| cal_sft_hn | Calibrated hard-negative SFT | = sft_hn | | | 42 | — | derived |
| router_hn_anc | S-HN detector + G-anchor chooser (N7-B R3 pair) | = sft_hn + grpo_anc | | | 42 | — | derived (about 2× inference) |
| router_hn_sftorig | S-HN detector + original-SFT chooser | = sft_hn + sft_orig | | | 42 | — | derived |
| kimi_k31 | Kimi K3.1 (us.moonshotai.kimi-k3.1, us-east-1) | API | — | unknown | — | kimi | API, paid: new calls need approval |
| n9_e1 / e1w / e2 / e3 | N9 matched-data SFT / weighted SFT / contrastive / listwise | — | — | N9 train (prepared) | 42 | — | **NOT TRAINED** |

**Training compute** (from the run reports; single RTX 3090):

| Method | Training time |
|---|---|
| Original SFT | 1,250–1,254 s per seed (≈ 0.35 GPU-h) |
| GRPO C150 | 2,174–2,187 s per seed (≈ 0.61 GPU-h) |
| GRPO C300 | ≈ 73 GPU-min |
| N3 SFT arms | S-HN 1,428 s, control 1,389 s, curriculum 1,087 s |
| N4 GRPO arms | 30 min each (time-limited), on top of S-HN |
| SFT → GRPO / filtered GRPO | the SFT run plus 50 GRPO steps (≈ 0.2 GPU-h, estimated from 14.5 s per step; per-run walls are in the PT-era window logs) |

**Seeds:**
- Three seeds exist for original SFT and original GRPO (42 / 43 / 44).
- Every other trained method has one seed.
- Multi-seed results are reported separately from single-seed rows.
