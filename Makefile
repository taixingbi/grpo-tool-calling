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
        dataset-prepare sft-smoke sft-pilot sft-eval \
        environment-test grpo-smoke grpo-pilot grpo-eval feedback-simulation report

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

# ---- later phases: not implemented yet (each needs explicit approval to start) ----
dataset-prepare sft-smoke sft-pilot sft-eval \
environment-test grpo-smoke grpo-pilot grpo-eval feedback-simulation report:
	@echo "'$@' is not implemented yet (see ROADMAP.md)"; exit 1
