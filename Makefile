# Reproducible pipeline entry points.
#
# Windows note: `make` is not installed by default. Every target below is a
# single command you can copy and run directly in PowerShell; the Makefile
# exists so CI and Linux users get one-word commands.

PYTHON ?= python
CONFIG ?= configs/config.yaml

.PHONY: help setup data validate features train calibrate threshold evaluate \
        explain fairness monitor test lint api docker-build docker-run all clean

help:
	@echo "setup         install dependencies and the project in editable mode"
	@echo "data          download the Home Credit dataset from Kaggle"
	@echo "validate      run data validation and write the validation report"
	@echo "features      build the per-applicant feature matrix"
	@echo "train         train baseline + gradient boosting models"
	@echo "calibrate     fit and compare probability calibrators"
	@echo "threshold     optimise the decision threshold against the cost model"
	@echo "evaluate      final held-out test evaluation"
	@echo "explain       SHAP global/local analysis and reason codes"
	@echo "fairness      fairness audit across available proxies"
	@echo "monitor       PSI drift report"
	@echo "test          run the test suite"
	@echo "lint          ruff check"
	@echo "api           run the scoring API locally"
	@echo "all           validate -> features -> train -> calibrate -> threshold -> evaluate"

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

data:
	$(PYTHON) scripts/download_data.py

validate:
	$(PYTHON) scripts/validate_data.py

features:
	$(PYTHON) scripts/build_features.py

train:
	$(PYTHON) scripts/train.py

calibrate:
	$(PYTHON) scripts/calibrate.py

threshold:
	$(PYTHON) scripts/optimize_threshold.py

evaluate:
	$(PYTHON) scripts/evaluate.py

explain:
	$(PYTHON) scripts/explain.py

fairness:
	$(PYTHON) scripts/fairness_audit.py

monitor:
	$(PYTHON) scripts/monitor.py

all: validate features train calibrate threshold evaluate explain fairness

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src api tests scripts

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t credit-risk-api:latest .

docker-run:
	docker run --rm -p 8000:8000 credit-risk-api:latest

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ */__pycache__ */*/__pycache__
