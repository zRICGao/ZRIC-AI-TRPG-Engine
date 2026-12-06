PYTHON ?= python
ENV_FILE ?= .env.docker
COMPOSE = docker compose $(if $(wildcard $(ENV_FILE)),--env-file $(ENV_FILE)) -f compose.yaml
LOCAL = $(COMPOSE) -f compose.local.yaml
GPU = -f compose.helpers-gpu.yaml

.PHONY: run run-local run-gpu run-remote run-remote-gpu prepare-model stop logs smoke smoke-live

run: run-local

run-local: prepare-model
	$(LOCAL) --profile local up --build -d --wait

run-gpu: prepare-model
	$(LOCAL) $(GPU) --profile local up --build -d --wait

run-remote:
	$(COMPOSE) up --build -d --wait

run-remote-gpu:
	$(COMPOSE) $(GPU) up --build -d --wait

prepare-model:
	$(LOCAL) run --rm prepare-model

stop:
	$(LOCAL) --profile local down

logs:
	$(LOCAL) --profile local logs --follow

smoke:
	$(PYTHON) scripts/smoke_deployment.py

smoke-live:
	$(PYTHON) scripts/smoke_deployment.py --live
