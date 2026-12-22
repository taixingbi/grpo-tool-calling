# grpo-tool-calling. Phase 0 targets run on CPU only; no target here touches a GPU or a paid API.
PY ?= .venv/bin/python
PYI = $(PY) -I

.PHONY: help setup test test-unit dataset-download dataset-audit docker-cpu docker-test \
        dataset-prepare baseline-smoke baseline-pilot baseline-full sft-smoke sft-pilot sft-eval \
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

# ---- later phases: not implemented yet (each needs explicit approval to start) ----
dataset-prepare baseline-smoke baseline-pilot baseline-full sft-smoke sft-pilot sft-eval \
environment-test grpo-smoke grpo-pilot grpo-eval feedback-simulation report:
	@echo "'$@' is not implemented yet (see ROADMAP.md)"; exit 1
