PY ?= venv/bin/python

.PHONY: dev api test eval lint typecheck

# Not implemented yet: needs the UI (Phase 6). Use `make api` for the backend alone.
dev:
	@echo "make dev is not implemented yet (needs the UI, Phase 6; try make api)"; exit 1

# The FastAPI backend on http://127.0.0.1:8000 (override with HOST / PORT). Serves ui/dist if built.
HOST ?= 127.0.0.1
PORT ?= 8000
api:
	$(PY) -m uvicorn agent4target.api:app --host $(HOST) --port $(PORT)

test:
	$(PY) -m pytest tests/ --cov

# Offline evals: recorded fixtures + mock LLM, no network. Writes evals/report.json.
eval:
	$(PY) evals/run_evals.py --offline

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy --strict agent4target
