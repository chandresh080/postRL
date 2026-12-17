PYTHON ?= python3
PYTHONPATH ?= src

.PHONY: setup test lint check data

setup:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

check: lint test

data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/generate_data.py \
		--config configs/smoke.yaml --output-dir data/gridrl/smoke
