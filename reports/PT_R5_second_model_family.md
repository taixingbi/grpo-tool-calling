# Paper 1 — PT-R5: second model family (IBM Granite 3.1 2B Instruct)

**Decision:** D-078 (pre-registered in `reports/PT_R1_replication_protocol.md` §3).

## Model selection (before any evaluation)

| Candidate | Access | Licence | Decision |
|---|---|---|---|
| Llama 3.2 3B Instruct (preferred) | gated; this account has no access (HTTP 401 on the model files) | Llama 3.2 Community | **not used**; no ungated mirror used, to avoid bypassing the licence gate |
| Gemma 2 2B it | gated (licence acceptance) | Gemma | not used |
| **IBM Granite 3.1 2B Instruct** @ `bbc2aed5` | ungated | Apache-2.0 | **selected** |
| Phi-3.5-mini (3.8B), SmolLM2 1.7B | ungated | MIT / Apache-2.0 | alternatives (Phi: about 2.5× the compute of the 1.5B Qwen; SmolLM2: a Llama-architecture model from another lab) |

**Why Granite:**
- an independent lineage (IBM), so a genuinely different model family;
- 2.5B parameters, close to the 1.5B Qwen;
- LoRA support in vLLM 0.17.1 (`GraniteForCausalLM` implements `SupportsLoRA`) and in PEFT, with the same q / k / v / o / gate / up / down projection names;
- its chat template is deterministic when a system message is given (no date injection).

**Interface:**
- the same R_name routing prompt, items, parser, 0 / 1 reward and selection rule;
- the prompt is rendered with Granite's own chat template (`<|start_of_role|>system<|end_of_role|>…<|end_of_text|>`);
- SFT completion: `<identifier><|end_of_text|>`;
- GRPO stops at `<|end_of_text|>`, which is also the pad token.

**Not done for Granite:** no representation search (R_name is fixed a priori; the frozen base's R_id dev accuracy is reported for description only).

**Inputs:** `data/manifests/derived/pt_r_inputs.json`:
- SFT: 8,000 rows, 3.40 M tokens, max 827;
- GRPO pool: the same 3,000 prompts;
- validation: the same 300 dev rows.

## Status: NOT RUN (deferred)

**Granite has no results:** M0 (frozen), M1 (SFT), M2 (GRPO) and M3 (SFT → GRPO) were **not trained or evaluated**.
- **Why:** window R2 was cancelled by the research-priority update (frontier-model baseline first, D-079).
- **What exists:** the model is cached on gpu-node-1, the inputs are built and hashed, and the trainer / serve / merge code paths for Granite are committed. The window plan is `scripts/gpu/plans/pt_r2.plan` / `pt_r2_jobs.txt`, with sanity runs and the memory gate.
- **Code-path testing:** these paths were exercised only by unit tests and a CPU check of the GRPO trainer. The Granite CPU dry run of the SFT trainer was stopped before finishing, to free node resources.

**Consequence:** every Paper 1 conclusion is still limited to **one model family** (Qwen2.5). Whether the SFT > GRPO > base ordering replicates across families remains **open**.
