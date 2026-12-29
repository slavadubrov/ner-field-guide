.DEFAULT_GOAL := help
.PHONY: help setup setup-models demo examples data sweep compare format lint types scan test check

MODEL ?= gliner25
# The first run downloads these models, 4.3 GB together.
MODELS ?= encoder gliner gliner25 gliner-bi gliner-bi-cached gliner-multi gliner2
DEV ?= artifacts/few-nerd-validation.json
TEST ?= artifacts/few-nerd-test-2000.json

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-13s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked packages without the models
	uv sync --locked

setup-models: ## Install PyTorch and all other optional packages too
	uv sync --locked --all-extras

# ---- One model ------------------------------------------------------------------

demo: ## Score a list of four names on three texts: no model, no download
	uv run --locked python -m ner_demo.evaluate

examples: ## Show what a model finds in three texts: make examples MODEL=encoder
	uv run --locked --all-extras python -m ner_demo.quickstart --model $(MODEL) --examples --download

# ---- Compare models -------------------------------------------------------------

data: ## Download 500 validation and 2,000 test sentences of Few-NERD
	uv run --locked --extra data python -m ner_demo.data --split validation --limit 500
	uv run --locked --extra data python -m ner_demo.data --split test --limit 2000 \
	  --exclude artifacts/few-nerd-validation.json --output artifacts/few-nerd-test-2000.json

sweep: ## Choose the threshold of each model on DEV, the validation sentences
	uv run --locked --all-extras python -m ner_demo.evaluate --dataset $(DEV) --models $(MODELS) \
	  --sweep 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 0.97 --repeats 1 --warmups 0 --download \
	  --output artifacts/thresholds.json

compare: ## Score the models with these thresholds on TEST, the test sentences
	uv run --locked --all-extras python -m ner_demo.evaluate --dataset $(TEST) --models $(MODELS) \
	  --thresholds-from artifacts/thresholds.json --repeats 1 --download \
	  --output artifacts/comparison.json

# ---- Checks ---------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests with stand-ins for the models and the API
	uv run --locked --extra teacher --extra onnx python -m unittest discover -s tests

check: lint types scan test ## All four checks; run them before a commit
