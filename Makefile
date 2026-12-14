# ============================================================================
# GraphGuard AI - Day 03 · Fraud Detection with Graph Neural Networks
#
# Every target is idempotent and CPU-friendly. On Windows without `make`,
# use the PowerShell equivalent:  .\scripts\pipeline.ps1 <target>
# ============================================================================

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip
APP    := app/app.py

.DEFAULT_GOAL := help

.PHONY: help setup download-data preprocess explore train-baseline train-gnn \
        evaluate run test lint format clean all

help: ## List available targets
	@echo "GraphGuard AI - available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-18s %s\n", $$1, $$2}'

setup: ## Install Python dependencies (CPU torch)
	$(PIP) install --upgrade pip
	$(PIP) -r requirements.txt

download-data: ## Fetch the Elliptic dataset into data/raw/
	$(PYTHON) -m src.data.download

preprocess: ## Build processed artefacts + dataset statistics
	$(PYTHON) -m src.data.preprocessing

explore: ## Generate EDA figures into outputs/figures/
	$(PYTHON) -m src.graph.visualization

train-baseline: ## Train Logistic Regression + XGBoost (time-aware split)
	$(PYTHON) -m src.training.train_baseline

train-gnn: ## Train GCN + GraphSAGE (transductive, early stopping)
	$(PYTHON) -m src.training.train_gnn

evaluate: ## Compute metrics, plots and the experiment report
	$(PYTHON) -m src.training.evaluation

run: ## Launch the Streamlit demo on http://localhost:8501
	$(PYTHON) -m streamlit run $(APP)

test: ## Run the pytest suite (no dataset download required)
	$(PYTHON) -m pytest tests -q

lint: ## Ruff lint (fails on errors)
	$(PYTHON) -m ruff check src app tests scripts

format: ## Ruff auto-fix + format
	$(PYTHON) -m ruff check --fix src app tests scripts
	$(PYTHON) -m ruff format src app tests scripts

clean: ## Remove generated figures, reports and caches (keeps data + models)
	rm -rf outputs/figures/*.png outputs/reports/*.md
	rm -rf **/__pycache__ .pytest_cache .ruff_cache
	@echo "cleaned generated outputs (models and metrics preserved)"

all: ## Full pipeline: preprocess -> explore -> train -> evaluate
	$(MAKE) preprocess
	$(MAKE) explore
	$(MAKE) train-baseline
	$(MAKE) train-gnn
	$(MAKE) evaluate
