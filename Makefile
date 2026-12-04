.PHONY: test validate evaluate-shared-corpus benchmark-simulation benchmark-real reproduce-simulation reproduce-real clean help

PYTHON ?= python3
REAL_BACKEND ?= groq
REAL_MODEL ?= llama3-8b-8192
REAL_MAX_ITEMS ?= 60
REAL_MAX_RAGTRUTH ?=
REAL_MAX_HALUEVAL ?=
REAL_SEED ?= 42

help:
	@echo "Available targets:"
	@echo "  test                  - Run full backend pytest suite (no external API keys required)"
	@echo "  validate              - Validate NLI judge in strict mode against human-labelled validation set"
	@echo "  benchmark-simulation  - Run simulation/synthetic benchmark (run_benchmark.py; NOT real LLM inference)"
	@echo "  benchmark-real        - Run strict real-model experiment with deterministic balanced sampling"
	@echo "                          (REAL_MAX_ITEMS splits 50/50 across RAGTruth & HaluEval unless"
	@echo "                           REAL_MAX_RAGTRUTH / REAL_MAX_HALUEVAL are set; seed=REAL_SEED)"
	@echo "  reproduce-simulation  - Run validate + simulation benchmark (explicitly simulation-only)"
	@echo "  reproduce-real        - Run validate + strict real-model experiment"
	@echo "  clean                 - Remove cache and pytest artifacts"

test:
	cd backend && $(PYTHON) -m pytest tests/ -v -m "not paid_api"

validate:
	$(PYTHON) backend/scripts/validate_judge.py --strict --calibrate

evaluate-shared-corpus:
	$(PYTHON) backend/scripts/evaluate_shared_corpus.py

benchmark-simulation:
	$(PYTHON) backend/scripts/run_benchmark.py

benchmark-real:
	$(PYTHON) backend/scripts/run_real_experiment.py \
		--backend $(REAL_BACKEND) \
		--model $(REAL_MODEL) \
		--max-items $(REAL_MAX_ITEMS) \
		--seed $(REAL_SEED) \
		$(if $(REAL_MAX_RAGTRUTH),--max-ragtruth $(REAL_MAX_RAGTRUTH),) \
		$(if $(REAL_MAX_HALUEVAL),--max-halueval $(REAL_MAX_HALUEVAL),) \
		--strict

reproduce-simulation: validate benchmark-simulation
	@echo "=========================================================="
	@echo "Simulation benchmark and judge validation completed."
	@echo "NOTE: This target executed synthetic/simulation data only, NOT real-model LLM inference."
	@echo "=========================================================="

reproduce-real: validate benchmark-real
	@echo "=========================================================="
	@echo "Real-model experiment and judge validation completed!"
	@echo "Reports saved to backend/data/benchmarks/ & backend/data/experiments/"
	@echo "=========================================================="

clean:
	rm -rf backend/data/cache/*.jsonl
	rm -rf backend/.pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
