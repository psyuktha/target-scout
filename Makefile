PY ?= venv/bin/python

.PHONY: dev api ui-build test eval lint typecheck

# API (:API_PORT, default 8000) and UI dev server (:5173, proxies /api to the API) together.
# Ctrl-C stops both. If 8000 is taken: make dev API_PORT=8001
# Uses the mock LLM unless LLM_PROVIDER is already set; set DATA_MODE=fixtures to work offline.
LLM_PROVIDER ?= mock
export LLM_PROVIDER
API_PORT ?= 8000
dev: ui/node_modules
	@trap 'kill 0' INT TERM EXIT; \
	$(PY) -m uvicorn agent4target.api:app --host 127.0.0.1 --port $(API_PORT) --reload & \
	VITE_API_TARGET=http://localhost:$(API_PORT) npm --prefix ui run dev & \
	wait

ui/node_modules: ui/package-lock.json
	npm --prefix ui ci
	@touch ui/node_modules

# Production build; `make api` then serves ui/dist.
ui-build: ui/node_modules
	npm --prefix ui run build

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
