# Типовой прогон: make all
# Офлайн (без Docker/Triton): make offline
PYTHON ?= python
COMPOSE ?= docker compose

.PHONY: help venv data index verify pack download up down logs offline test evaluate client all

help:
	@echo "Targets: data index verify pack download up down offline test evaluate all"

data:
	$(PYTHON) scripts/prepare_data.py

index:
	$(PYTHON) scripts/build_index.py

verify:
	$(PYTHON) scripts/verify_artifacts.py

pack:
	$(PYTHON) scripts/pack_artifacts.py

download:
	$(PYTHON) scripts/download_artifacts.py

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs triton | grep -E "neighbors|READY|error" || true

offline:
	$(PYTHON) -m pytest -v tests/test_offline.py

test:
	$(PYTHON) -m pytest -v

evaluate:
	$(PYTHON) scripts/evaluate.py

client:
	$(PYTHON) -m simsearch.client "How do I undo the last git commit?"

all: data index verify up test evaluate
