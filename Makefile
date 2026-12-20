PY ?= venv/bin/python

.PHONY: dev test eval lint typecheck

# Not implemented yet: FastAPI backend (Phase 5) and UI (Phase 6).
dev:
	@echo "make dev is not implemented yet (needs the FastAPI backend and UI, Phases 5-6)"; exit 1

test:
	$(PY) -m pytest tests/ --cov

# Offline evals: recorded fixtures + mock LLM, no network. Writes evals/report.json.
eval:
	$(PY) evals/run_evals.py --offline

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy --strict agent4target
