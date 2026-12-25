# Paper 1 — N4: GRPO pilot results

**Decision:** D-086.

**Status:** **NOT RUN (failed).**

## What happened

**The first GRPO job failed:**
- **Job:** `pt_n4_grpo_uni` (uniform GRPO from the merged S-HN step-248 checkpoint).
- **Error:** **CUDA out of memory** in its first rollout. Generating 64 sequences in one chunk (`gen_chunk: 64`) for prompts of up to about 2,400 tokens (K = 100) needed 4.8 GB more than the 1.8 GB free; 21.7 GB was in use.
- **Run state:** one optimizer step had completed before the failing step (logged; peak reserved 8.9 GB at a K ≤ 20 step).

**Consequences:**
- The window orchestrator aborts on a failed job, so **G-dyn and G-anchor never started.**
- The shared service was restored by the EXIT trap at 21:03:57 UTC: health 200, `/v1/models` lists Qwen2.5-7B-Instruct, test inference answered.
- It was verified again independently: health 200, model listed, chat "OK", GPU 20.2 GB.
- **Window downtime:** 5,729 s.

**Not restarted:** per this round's instructions, no configuration was changed and no new window was launched.

## The only GRPO measurement (anecdotal; one step)

**Uniform GRPO, step 1, on the hard-negative pool:**
- **Informative groups:** **5 of 8** mixed (non-zero advantage).
- **Reward mean:** 0.578.
- **Valid outputs:** 98.4%.
- **Entropy estimate:** 0.229 nats per token.

**Comparison with the old pool:** after SFT, the original pool gave about 1 informative group per step and an entropy of 0.03 (PT-R6). This supports H2 (the hard-negative pool gives GRPO a usable signal), **but it is a single step and is not evidence about accuracy.**

## Fix (proposed, not applied)

- **Code / config:** `gen_chunk: 16` (rollouts generated in four chunks per step; sampling semantics unchanged, the RNG stream differs) and `PYTORCH_ALLOC_CONF=expandable_segments:True` in the job environment.
- **Expected effect:** peak generation memory falls about 4×.
- **Order:** the dynamic-sampling arm (16 prompts drawn per step) should run after uniform GRPO with the same fix.
- **See:** [PT_N6_followup_plan.md](PT_N6_followup_plan.md).
