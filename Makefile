PY := .venv/bin/python

.PHONY: setup data trace test main analyse figures
setup:
	python3 -m venv .venv && $(PY) -m pip install -q -e ".[dev]"
data:
	PYTHON=$(PY) bash scripts/get_data.sh
trace:
	$(PY) -m weedsite.sites < data/raw/labels.csv
test:
	$(PY) -m pytest --cov=weedsite --cov-report=term-missing
	$(PY) -m ruff check src tests
main:
	$(PY) -m weedsite.experiment
analyse:
	$(PY) -m weedsite.analyse
figures:
	$(PY) -m weedsite.figures
	$(PY) -m weedsite.explorer
