# grpo-tool-calling. CPU targets by default. GPU targets run on gpu-node-1 only inside an
# explicitly opened window (gpu-window-open stops the shared vLLM service and needs approval).
# No target uses a paid API.
PY ?= .venv/bin/python
PYI = $(PY) -I
BFCL_PY = .venv-bfcl/bin/python
GORILLA = 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
GPU_HOST ?= gpu-node-1
REMOTE = ~/grpo-tool-calling

.PHONY: help setup setup-bfcl test test-unit dataset-download dataset-audit docker-cpu docker-test \
        splits-freeze prompts-render scorer-validate gpu-deploy gpu-window-open gpu-window-close \
        baseline-smoke baseline-pilot baseline-full baseline-fetch baseline-score \
        dataset-prepare p2-deploy sft-smoke sft-pilot sft-20k sft-eval \
        p3-tasks environment-test p3-prepare p3-deploy p3-window-pilot p3-window-full p3-eval p4-calibrate p4-data grpo-test p4-deploy p4-window-signal grpo-smoke grpo-pilot grpo-final grpo-eval feedback-simulation report

help:
	@grep -E "^[a-z0-9-]+:" Makefile | cut -d: -f1 | tr "\n" " "; echo

setup:              ## CPU venv, pinned (Python 3.11)
	uv venv --python 3.11 .venv && uv pip install --python $(PY) -r requirements-cpu.txt

test:               ## all tests (data tests skip if data/raw is absent)
	$(PY) -m pytest -q

test-unit:
	$(PY) -m pytest -q -m "not data"

dataset-download:   ## pinned-revision downloads + sha256 manifests (~0.4 GB; xLAM needs accepted HF terms)
	HF_HUB_DISABLE_TELEMETRY=1 $(PYI) scripts/download_data.py

dataset-audit:      ## writes results/P0_dataset_audit_stats.json
	$(PYI) scripts/dataset_audit.py

docker-cpu:
	docker build --target cpu -t grpo-tool-calling:cpu .

docker-test: docker-cpu
	docker run --rm -v "$(CURDIR)/data:/work/data" grpo-tool-calling:cpu

# ---- Phase 1 (CPU) ------------------------------------------------------------------------
setup-bfcl:         ## official BFCL scorer in its own venv (bfcl_eval pins numpy 1.26)
	uv venv --python 3.11 .venv-bfcl
	uv pip install --python $(BFCL_PY) soundfile \
	  "bfcl_eval @ git+https://github.com/ShishirPatil/gorilla.git@$(GORILLA)#subdirectory=berkeley-function-call-leaderboard"

splits-freeze:      ## one-time; refuses to overwrite data/splits/bfcl_v4_p1_splits.json
	$(PYI) scripts/freeze_bfcl_splits.py

prompts-render:     ## native + BFCL-official prompts, hashed (data/processed/)
	$(PYI) scripts/render_prompts.py

scorer-validate:    ## synthetic suite: custom vs official scorer
	$(PYI) scripts/build_scorer_suite.py
	$(PYI) scripts/compare_scorers.py results/P1_scorer_suite.jsonl results/P1_scorer_suite

baseline-fetch:     ## copy run outputs back from the GPU host
	mkdir -p results/p1_runs
	scp "$(GPU_HOST):$(REMOTE)/runs/*" results/p1_runs/

baseline-score:     ## official + custom scoring -> results/P1_*
	$(PYI) scripts/p1_evaluate.py

# ---- Phase 1 (GPU host) -------------------------------------------------------------------
gpu-deploy:         ## copy GPU scripts + prompts to the GPU host (no GPU use)
	ssh $(GPU_HOST) "mkdir -p $(REMOTE)/scripts/gpu $(REMOTE)/prompts"
	scp scripts/gpu/*.sh scripts/gpu/*.py $(GPU_HOST):$(REMOTE)/scripts/gpu/
	scp data/processed/p1_prompts_native.jsonl data/processed/p1_prompts_bfcl.jsonl $(GPU_HOST):$(REMOTE)/prompts/

gpu-window-open:    ## NEEDS APPROVAL: stops the shared vLLM service; watchdog restores after 90 min
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/window_open.sh 90"

gpu-window-close:   ## restores and verifies the shared vLLM service
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/window_close.sh"

# Stage targets refuse to run unless a window is open (run_stage.sh checks the service is down).
baseline-smoke:
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/wait_stage.sh p1b_smoke_native --prompts prompts/p1_prompts_native.jsonl --select smoke"

baseline-pilot:
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/wait_stage.sh p1c_pilot_dev_native --prompts prompts/p1_prompts_native.jsonl --select dev"

baseline-full:
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/wait_stage.sh p1d_full_holdout_native --prompts prompts/p1_prompts_native.jsonl --select holdout"
	ssh $(GPU_HOST) "bash $(REMOTE)/scripts/gpu/wait_stage.sh p1d_full_all_bfclprompt --prompts prompts/p1_prompts_bfcl.jsonl --select all"

# ---- Phase 2 (CPU) ------------------------------------------------------------------------
dataset-prepare:    ## P2 pools (audit, cleaning, decontamination) + tokenized mixtures + confirm prompts
	HF_HUB_DISABLE_TELEMETRY=1 $(PYI) scripts/download_data.py --only xlam_irrelevance when2call bfcl_v4_confirm
	$(PYI) scripts/p2_build_data.py
	$(PYI) scripts/p2_make_mixtures.py --val
	$(PYI) scripts/p2_make_mixtures.py smoke --n 400 --notool-frac 0.10
	for spec in "E1 0" "E2 0.05" "E3 0.10" "E4 0.20"; do set -- $$spec; \
	  $(PYI) scripts/p2_make_mixtures.py $$1 --n 5000 --notool-frac $$2; done
	$(PYI) scripts/p2_make_mixtures.py S20k_r05 --n 20000 --notool-frac 0.05
	$(PYI) scripts/p2_make_mixtures.py Sfull_r05 --n 57700 --notool-frac 0.05
	$(PYI) scripts/render_confirm_prompts.py

p2-deploy:          ## copy P2 code, config, plans and mixtures to the GPU host (no GPU use)
	ssh $(GPU_HOST) "mkdir -p $(REMOTE)/scripts/gpu/plans $(REMOTE)/src/training $(REMOTE)/configs $(REMOTE)/data/mix $(REMOTE)/prompts"
	scp scripts/gpu/*.sh scripts/gpu/*.py $(GPU_HOST):$(REMOTE)/scripts/gpu/
	scp scripts/gpu/plans/*.plan $(GPU_HOST):$(REMOTE)/scripts/gpu/plans/
	scp src/training/sft_train.py $(GPU_HOST):$(REMOTE)/src/training/
	scp configs/sft.yaml $(GPU_HOST):$(REMOTE)/configs/
	scp data/processed/p2/mix/*.jsonl.gz $(GPU_HOST):$(REMOTE)/data/mix/
	scp data/processed/p2_confirm_prompts_native.jsonl $(GPU_HOST):$(REMOTE)/prompts/

# ---- Phase 2 (GPU host): each target opens ONE consolidated window (NEEDS APPROVAL), runs the
# plan detached on the host, and always restores + verifies the shared vLLM service (trap + watchdog).
sft-smoke:
	ssh $(GPU_HOST) "cd $(REMOTE) && (setsid nohup bash scripts/gpu/p2_window.sh 40 scripts/gpu/plans/p2_w1_smoke.plan >/dev/null 2>&1 </dev/null &)"

sft-pilot:
	ssh $(GPU_HOST) "cd $(REMOTE) && (setsid nohup bash scripts/gpu/p2_window.sh 160 scripts/gpu/plans/p2_w2_pilot.plan >/dev/null 2>&1 </dev/null &)"

sft-20k:
	ssh $(GPU_HOST) "cd $(REMOTE) && (setsid nohup bash scripts/gpu/p2_window.sh 130 scripts/gpu/plans/p2_w3_20k.plan >/dev/null 2>&1 </dev/null &)"

sft-eval:           ## score the pilot ablation on dev -> results/P2_ablation_metrics.json + transitions CSV
	$(PYI) scripts/p2_evaluate.py --split dev --out results/P2_ablation_metrics.json \
	  --transitions results/P2_failure_transitions.csv \
	  E0=results/p2_runs/w2/p2_E0_dev.jsonl E1=results/p2_runs/w2/p2_E1_dev.jsonl \
	  E2=results/p2_runs/w2/p2_E2_dev.jsonl E3=results/p2_runs/w2/p2_E3_dev.jsonl E4=results/p2_runs/w2/p2_E4_dev.jsonl

# ---- Phase 3 (CPU) ------------------------------------------------------------------------
p3-tasks:           ## deterministic task datasets: pilot (80) + full (1,074) -> data/processed/p3, manifest
	$(PYI) scripts/p3_build_tasks.py

environment-test:   ## environment unit tests + all 12 quality gates on pilot and full sets
	$(PY) -m pytest -q tests/test_env.py
	$(PYI) scripts/p3_validate_env.py

p3-prepare:         ## general-capability suite prompts + BFCL multi-turn entries + executor equivalence audit
	$(PYI) scripts/p3_general_suite.py build
	$(BFCL_PY) -I scripts/bfcl_mt/export_entries.py data/processed/p3/bfcl_mt_entries.jsonl
	$(BFCL_PY) -I scripts/bfcl_mt/score.py equivalence data/processed/p3/bfcl_mt_entries.jsonl results/P3_bfcl_mt_equivalence.json

p3-deploy:          ## copy the P3 serving job and plans to the GPU host (no GPU use)
	scp scripts/gpu/*.sh $(GPU_HOST):$(REMOTE)/scripts/gpu/
	scp scripts/gpu/plans/p3_*.plan $(GPU_HOST):$(REMOTE)/scripts/gpu/plans/

# ---- Phase 3 (GPU windows; NEED APPROVAL: each stops and restores the shared vLLM service) ----
p3-window-pilot:    ## smoke + pilot for base and E2 (workstation drives rollouts through an SSH tunnel)
	bash scripts/p3_window_local.sh w1 scripts/gpu/plans/p3_w1_pilot.plan 75 scripts/gpu/plans/p3_w1_jobs.txt

p3-window-full:     ## full evaluation: all splits, E2 train sampling, general suite, BFCL multi-turn, latency
	bash scripts/p3_window_local.sh w2 scripts/gpu/plans/p3_w2_full.plan 230 scripts/gpu/plans/p3_w2_jobs.txt

p3-eval:            ## metrics, transitions, BFCL multi-turn scoring, general-capability comparison
	$(PYI) scripts/p3_report_all.py

# ---- Phase 4 (CPU) ------------------------------------------------------------------------
p4-calibrate:       ## reward R1-R3 calibration on train/dev traces -> results/P4_reward_metrics.json
	$(PYI) scripts/p4_reward_calibration.py
	$(PY) -m pytest -q tests/test_p4_reward.py

p4-data:            ## GRPO task pool, demo pool, execution-verified SFT demonstrations (+ manifests)
	$(PYI) scripts/p4_build_pools.py
	$(PYI) scripts/p4_build_demos.py

grpo-test:          ## multi-turn GRPO unit tests (torch tests skip without torch; run on the node for all 10)
	$(PY) -m pytest -q tests/test_grpo.py

p4-deploy:          ## copy P4 code, configs, pools and plans to the GPU host (no GPU use)
	scp scripts/gpu/*.sh scripts/gpu/merge_lora.py $(GPU_HOST):$(REMOTE)/scripts/gpu/
	scp scripts/gpu/plans/p4_*.plan $(GPU_HOST):$(REMOTE)/scripts/gpu/plans/
	scp -r src configs $(GPU_HOST):$(REMOTE)/
	scp -r data/processed/p4 $(GPU_HOST):$(REMOTE)/data/processed/

# ---- Phase 4 (GPU windows; each stops and restores the shared vLLM service) ----------------
p4-window-signal:   ## P4-B: Base/E2 sampled train rollouts (T=1, n=8)
	OUT_ROOT=results/p4_runs bash scripts/p3_window_local.sh w1 scripts/gpu/plans/p4_w1_signal.plan 45 scripts/gpu/plans/p4_w1_jobs.txt

grpo-smoke:         ## 5-step GRPO smoke for C and D + arm E execution SFT
	bash scripts/p4_window_train.sh w2 scripts/gpu/plans/p4_w2_smoke.plan 120

grpo-pilot:         ## 40-step pilots C, D, F with dev evaluation of steps 10/20/30/40 (three windows)
	OUT_ROOT=results/p4_runs RUNPREFIX=p4_w3 WAIT_LOOPS=1800 MODELS="c010 c020 c030 c040" bash scripts/p3_window_local.sh w3 scripts/gpu/plans/p4_w3_armC.plan 170 scripts/gpu/plans/p4_w3_jobs.txt
	OUT_ROOT=results/p4_runs RUNPREFIX=p4_w4 WAIT_LOOPS=1800 MODELS="d010 d020 d030 d040" bash scripts/p3_window_local.sh w4 scripts/gpu/plans/p4_w4_armD.plan 170 scripts/gpu/plans/p4_w4_jobs.txt
	OUT_ROOT=results/p4_runs RUNPREFIX=p4_w5 WAIT_LOOPS=1800 MODELS="e f010 f020 f030 f040" bash scripts/p3_window_local.sh w5 scripts/gpu/plans/p4_w5_armF.plan 170 scripts/gpu/plans/p4_w5_jobs.txt

grpo-final:         ## final window (run once): selected checkpoints + Base/E2 on holdouts, general suite, BFCL
	OUT_ROOT=results/p4_runs RUNPREFIX=p4_w6 WAIT_LOOPS=3600 MODELS="base e2 c040 d020 e f030" bash scripts/p3_window_local.sh w6 scripts/gpu/plans/p4_w6_final.plan 200 scripts/gpu/plans/p4_w6_jobs.txt

grpo-eval:          ## same-window paired comparisons -> results/P4_comparison.json
	$(PYI) scripts/p4_final_compare.py

# ---- later phases: not implemented yet (each needs explicit approval to start) ----
feedback-simulation report:
	@echo "'$@' is not implemented yet (see ROADMAP.md)"; exit 1
