.PHONY: help install sync format format-fix lint typecheck test demo demo-live app build docker-build docker-run obs-demo obs-live obs-stop obs-smoke obs-clean check clean

PYTHON ?= 3.12
UV ?= uv

help: ## Show available Make targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime and dev dependencies with uv
	$(UV) sync --python $(PYTHON) --extra dev

sync: install ## Alias for install

format: ## Check formatting with Ruff
	$(UV) run --no-sync ruff format --check src tests scripts

format-fix: ## Apply formatting with Ruff
	$(UV) run --no-sync ruff format src tests scripts

lint: ## Run Ruff linter
	$(UV) run --no-sync ruff check src tests scripts

typecheck: ## Run strict mypy type checking
	$(UV) run --no-sync mypy src

test: ## Run unit and integration test suite (no live API calls)
	$(UV) run --no-sync pytest --cov=agriculture_research --cov-report=term-missing

demo: ## Run CLI demonstration in deterministic offline demo mode
	$(UV) run --no-sync python scripts/demo_research.py --mode demo

demo-live: ## Run CLI demonstration in live Gemini + Google Search mode (requires GEMINI_API_KEY)
	$(UV) run --no-sync python scripts/demo_research.py --mode live

app: ## Launch the Streamlit Crop Research Journey application
	$(UV) run --no-sync python scripts/run_app.py

build: ## Build wheel and source distributions
	$(UV) build

docker-build: ## Build production Docker image
	docker build -t gemini-agriculture-research-assistant:v0.2.0 .

docker-run: ## Run Docker container locally on port 8501 in demo mode
	docker run --rm -p 8501:8080 -e AGRI_RESEARCH_MODE=demo gemini-agriculture-research-assistant:v0.2.0

obs-demo: ## Start complete Docker Compose observability stack in demo mode
	./scripts/run_all.sh demo

obs-live: ## Start complete Docker Compose observability stack in live mode
	./scripts/run_all.sh live

obs-stop: ## Stop Docker Compose observability stack (preserving volumes)
	./scripts/run_all.sh stop

obs-smoke: ## Run observability stack end-to-end smoke checks
	./scripts/run_all.sh smoke

obs-clean: ## Stop observability stack and delete local telemetry volumes
	./scripts/run_all.sh clean

check: format lint typecheck test build ## Run all local quality gates

clean: ## Remove build, test, and linter caches
	rm -rf dist build .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov coverage.xml
