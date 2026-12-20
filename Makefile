PY ?= venv/bin/python

.PHONY: dev test eval lint typecheck

# Not implemented yet: FastAPI backend (Phase 5) and UI (Phase 6).
dev:
	@echo "make dev is not implemented yet (needs the FastAPI backend and UI, Phases 5-6)"; exit 1

test:
	$(PY) -m pytest tests/ --cov

# Not implemented yet: evals/run_evals.py arrives in Phase 4.
eval:
	@echo "make eval is not implemented yet (needs evals/run_evals.py, Phase 4)"; exit 1

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy --strict agent4target
