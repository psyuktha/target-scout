# MLflow evals and a real LLM agent for TargetScout

Dec 20, 2026 · @testersura

This is the build spec for upgrading the `target-scout` repo into a tested, traced, UI-fronted LangGraph agent. It is written to be handed to Claude Code: read every section, then work down the Definition of done.

> **Decisions log:** see [Decisions (Dec 20, 2026)](#decisions-dec-20-2026) at the end of this file. Where it conflicts with the sections below, the decisions win.

## Add a real LLM agent

Add a planner node and a reflection loop, so the LLM decides what the graph does rather than only writing its final text.

`explanation_agent.py` is deterministic today — its own comment says there are no LLM calls. Two ways to change that:

**Option A, weak.** Swap the template explanation for an LLM call. Easy, but it is text generation at the end of a fixed pipeline, not an agent.

**Option B, what the posting asks for.** Put the LLM in control of routing:

| Node | What it does |
| --- | --- |
| `plan_node` | The LLM reads the gene and optional disease, then picks which sources to query and in what order. A dark gene does not need a DepMap call; a known drug target does. |
| `collect_node` | Unchanged, but runs only the chosen agents. |
| `score_node` | Unchanged. |
| `reflect_node` | The LLM reads the evidence bundle and either returns the explanation or asks for another collection round: `{"action": "retry", "sources": ["pubmed"], "reason": "..."}`. Capped at 2 extra rounds so it terminates. |

Keep the deterministic explanation as a fallback on any LLM failure, and keep the old path behind `--no-llm`. That keeps the unit tests offline and fast.

The result is a graph with a conditional edge and a loop, which is what LangGraph is for, and something concrete to talk through in an interview.

## MLflow evals

MLflow replaces the hand-rolled `run_evals.py`: one autolog line traces the whole graph, and `mlflow.genai.evaluate()` runs the harness.

[`mlflow.langchain.autolog()`](https://mlflow.org/cookbook/langgraph-agent/) instruments both LangChain and LangGraph, so every `invoke()` call produces a trace with nested spans for each node, tool call and LLM interaction.

[`mlflow.genai.evaluate()`](https://docs.databricks.com/aws/mlflow3/genai/eval-monitor/concepts/eval-harness) then runs the app against an evaluation dataset and applies scorers. Data can be a DataFrame, a list of dicts or an MLflow `EvaluationDataset`; scorers are built-in or custom.

### Scorers

| Scorer | Type | What it checks |
| --- | --- | --- |
| `tier_match` | code | Predicted HIGH/MEDIUM/LOW equals the golden label |
| `score_in_range` | code | Aggregate score inside the expected band |
| `sources_sufficient` | code | The planner picked the sources the gene needed |
| `no_hallucinated_numbers` | code | Every figure in the explanation appears in the evidence bundle |
| `Correctness` | built-in judge | Explanation against a reference answer |
| `Safety` | built-in judge | No unhedged clinical claims |

A [code-based scorer](https://docs.databricks.com/gcp/en/mlflow3/genai/eval-monitor/custom-scorer-dev-workflow) is a function with the `@scorer` decorator, so the four custom ones are a few lines each. The built-in judges come from `mlflow.genai.scorers` and need an LLM key, since judges are scorers that use LLMs for evaluation.

### CI strategy

Run the code scorers on every push — free, no network. Run the LLM judges on a manual trigger or weekly, and commit the MLflow run as an artifact.

Put a screenshot of the MLflow trace view in the README. Nested spans showing the planner choosing tools is the most convincing artifact you can show for this role.

## Revised time and priority

With the LLM agent, MLflow and the UI, the project is roughly 10–11 hours of work (7–8 without the UI), against the 4–5 hours first estimated.

If time is short, do them in this order:

1. Tests, shared service layer, MCP server, CI — non-negotiable, this is the posting’s core ask
2. LLM planner and reflection loop
3. MLflow tracing and code scorers
4. FastAPI backend and the Analyze screen, then the Evals screen
5. Compare screen and LLM judges — cut these first if time runs out

A reasonable split is items 1–3 on day one and items 4–5 on day two. If you must apply today, finish and push item 1 first, link the repo, and add the rest afterwards.

## Repo state and ground rules

The repo already has a working 4-node LangGraph pipeline; the gaps are tests, evals, an LLM, an MCP server, CI and a UI.

### What exists today

- `run.py` CLI: `python run.py BRCA1`, saves `results/<gene>_evidence.json`.
- `agent4target/orchestrator.py` and `orchestrator_async.py`: LangGraph graph `resolve → collect → score → explain`, state is a `PipelineState` TypedDict.
- `agent4target/agents/`: `opentargets.py`, `pharos.py`, `depmap.py`, `pubmed.py`, all subclasses of `BaseAgent` (async httpx, retries, `collect(target_symbol)`).
- `schemas.py`: Pydantic models, including `EvidenceBundle` with `genetic_evidence`, `druggability_evidence`, `dependency_evidence`, `literature_evidence`, `aggregate_score`, `explanation`, `errors`.
- `scoring_agent.py` and `explanation_agent.py`: deterministic, no LLM. Tiers: score ≥ 0.65 HIGH, ≥ 0.35 MEDIUM, else LOW.
- Saved fixtures: `results/brca1_evidence.json`, `egfr_evidence.json`, `kras_evidence.json`, `tp53_evidence.json`.
- `requirements.txt`: httpx, pydantic, pandas, langgraph. Python 3.11+.

### Fix these first

1. The README promises `pytest tests/`, but there is no `tests/` folder. Create it (see the change list).
2. Two orchestrators exist (`orchestrator.py`, `orchestrator_async.py`). Check which one `run.py` imports, keep that one as canonical, and delete or re-export the other.
3. `run.py` writes into `results/` on every run, which overwrites the committed fixtures. Add `--no-save` and `--out-dir`; tests and evals must never write to `results/`.
4. The README clone URL still says `[your-github-handle]/agent4target`. Replace it with `psyuktha/target-scout`.
5. When gene resolution fails, only Open Targets is skipped (it needs the Ensembl ID); PHAROS, DepMap and PubMed still run and the score is computed from whatever they return, with a warning on the bundle. The score is 0.000 only when no source returns data at all. Keep that behaviour, and cover both cases with a test. *(Corrected Dec 20, 2026: the original wording said the score drops to 0.000, which came from a sandbox run where every host was blocked.)*

### Ground rules

- Full type annotations; `mypy --strict` clean on `agent4target/`; `ruff` clean.
- Tests run fully offline: no network, no LLM key. Use the committed fixtures and `respx` for HTTP.
- The LLM provider is chosen by environment variables, never hard-coded: `LLM_PROVIDER` (`mock` or `google_genai`), `LLM_MODEL`, and `GOOGLE_API_KEY`. Build it on LangChain’s `init_chat_model` so changing provider is a config change. Build and test with `mock` first; switch to Gemini only after the offline tests pass.
- Every LLM call has a timeout, a retry cap, and a deterministic fallback. The pipeline must still finish with no key set.
- No secrets in the repo; add `.env.example`.
- Keep the existing CLI behaviour working with a `--no-llm` flag as the default for tests.

## Target architecture

*Diagram: The LLM picks the sources, then checks the evidence before explaining (new LangGraph flow · 7 steps, 1 decision, 1 retry loop)*

The planner picks the sources and `collect` runs only those. `reflect` then either accepts the evidence and writes the explanation, or sends the graph back to `collect` for at most two extra rounds.

Add these keys to `PipelineState`: `plan: list[str]` (sources chosen), `round: int` (collection rounds done), `reflection: dict` (last reflect decision and reason).

## UI plan

Build a small React app with three screens — Analyze, Compare, Evals — on a FastAPI backend that wraps the same graph. The UI exists to make the agent’s decisions visible: what the planner chose, which sources answered, when `reflect` retried, and how the score was built.

### Stack

- Backend: `agent4target/api.py`, FastAPI + uvicorn, server-sent events (SSE) for live run progress.
- Frontend: `ui/`, Vite + React + TypeScript + Tailwind, `recharts` for charts. Dev server proxies `/api` to `localhost:8000`; in production FastAPI serves `ui/dist`.
- One command to run both: `make dev`. Document it in the README.
- Fallback if time is short: a single-file Streamlit app with the same three tabs, calling the same `/api` functions in-process. Roughly one hour instead of three.

### Screens

| Screen | Route | Purpose | Backend |
| --- | --- | --- | --- |
| Analyze | `/` | Score one gene and watch the agent work | `GET /api/analyze/stream` |
| Compare | `/compare` | Rank 2–6 genes side by side | `POST /api/compare` |
| Evals | `/evals` | Show the latest golden-dataset eval report | `GET /api/evals/latest` |

### Analyze screen (home)

- **Header:** app name, plus two status chips from `/api/health`: data mode (`live` or `offline fixtures`) and LLM (`provider / model` or `off`).
- **Input bar:** gene symbol field (auto-uppercase, Enter submits), optional disease field, “Use LLM agent” toggle (disabled with a tooltip when no key is configured), Run button, and example chips: BRCA1, EGFR, KRAS, TP53.
- **Agent run panel (left):** a vertical timeline with one row per step — `resolve`, `plan`, `collect`, `score`, `reflect`, explanation. Each row shows a status icon (waiting, running, done, failed, skipped) and duration in ms.
  - `plan` row: the chosen sources and the planner’s reason.
  - `collect` row: one sub-row per source (Open Targets, PHAROS, DepMap, PubMed) with its own status and duration. A retry round appears as a second `collect` group labelled “round 2”.
  - `reflect` row: the decision (accept or retry) and its reason.
- **Result panel (right):**
  - Aggregate score as a large number with a tier badge (HIGH, MEDIUM, LOW). The badge carries the word, not only a colour.
  - Four horizontal bars, one per source, scaled 0–1 with the value printed. A source with no data shows “no data” with a hatched bar, never a zero.
  - Explanation text.
  - Supporting evidence as a bullet list.
  - Warnings list, shown only when `errors` or warnings exist.
  - Actions: Copy JSON, Download JSON, and “Open trace in MLflow” (shown only when `MLFLOW_UI_URL` is set).
- **Recent runs (sidebar):** cached results from `results/`, newest first. Clicking one loads it instantly without re-running.

### Compare screen

- Multi-gene input (chips, 2–6 genes), Run button.
- Sortable table: gene, tier, aggregate score, and the four source scores.
- Grouped bar chart of the four source scores per gene.
- Clicking a row opens that gene on the Analyze screen.

### Evals screen

- Summary cards: number of cases, tier accuracy, score-in-range rate, grounded-explanation rate, average latency.
- Per-case table: gene, expected tier, predicted tier, score, expected range, one pass/fail chip per scorer, latency. A “failed only” filter.
- Link to the MLflow UI for the run.
- Empty state: “No eval report yet. Run `python evals/run_evals.py`.”

### States every screen must handle

- **Loading:** skeleton blocks; on Analyze, the timeline streams in as events arrive. No polling.
- **Partial data:** a failed source shows a warning chip and “no data”; the run still completes.
- **Unknown gene:** a clear message with the example chips as suggestions.
- **Error:** a banner with the message from the API; the form stays usable.
- **Empty:** first visit shows the input bar and the recent-runs list only.

### Not in scope

Authentication, accounts, a database, a mobile layout, and dark mode. Laptop width is enough.

## API contract

The CLI, the FastAPI app, the MCP server and the eval harness all call one shared service layer, so there is a single place that runs the graph.

Create `agent4target/service.py` with two functions:

- `analyze_gene(gene, disease=None, use_llm=True, emit=None) -> EvidenceBundle`. `emit` is an optional callback that receives progress events (below); the graph nodes call it.
- `compare_genes(genes, use_llm=False) -> list[GeneSummary]`, where `GeneSummary` holds gene, tier, aggregate score, the four source scores and any errors.

Pass `emit` into the graph through `config["configurable"]` so nodes stay pure and testable.

### Endpoints

| Method and path | Returns |
| --- | --- |
| `GET /api/health` | `{mode: "live" or "fixtures", llm: {enabled, provider, model} or null, mlflow_ui_url: string or null}` |
| `GET /api/analyze/stream?gene=&disease=&use_llm=` | SSE stream of the events below, closed after `result` or `error` |
| `POST /api/compare` with `{genes: [...], use_llm: false}` | `{results: [GeneSummary, ...]}` |
| `GET /api/results` | Cached runs from `results/`: `[{gene, aggregate_score, tier, created_at}]`, newest first |
| `GET /api/results/{gene}` | One cached `EvidenceBundle` as JSON |
| `GET /api/evals/latest` | The newest eval report (shape below); `404` when none exists |

Errors use one shape, `{"error": {"code": "...", "message": "..."}}`, with these codes: `gene_not_found` (404), `invalid_input` (422), `internal` (500). A run where some sources fail is not an error: it returns a bundle with `errors` filled in.

### SSE events for the Analyze screen

Each message is `event: <name>` plus a JSON `data:` line.

| Event | Data | UI effect |
| --- | --- | --- |
| `run_start` | `{gene, use_llm}` | Reset the timeline |
| `step_start` | `{step, round}` | Mark the step running. `step` is one of `resolve`, `plan`, `collect`, `score`, `reflect`, `explain` |
| `plan` | `{sources: [...], reason}` | Fill the plan row |
| `source_result` | `{source, status, duration_ms, message}` | Update one source sub-row. `status` is `ok`, `failed` or `skipped` |
| `reflect` | `{action, reason, sources}` | Fill the reflect row. `action` is `accept` or `retry` |
| `step_end` | `{step, duration_ms, summary}` | Mark the step done |
| `result` | `{bundle, tier}` | Render the result panel |
| `error` | `{code, message}` | Show the error banner |

When `use_llm` is false, skip the `plan` and `reflect` events; the UI hides those rows.

### Eval report shape (`evals/report.json`)

```json
{
  "run_id": "string",
  "created_at": "ISO 8601",
  "mode": "offline or live",
  "summary": {"n_cases": 0, "tier_accuracy": 0.0, "score_in_range_rate": 0.0, "grounded_rate": 0.0, "avg_latency_ms": 0},
  "cases": [
    {"gene": "EGFR", "expected_tier": "HIGH", "predicted_tier": "HIGH", "score": 0.0,
     "expected_min": 0.0, "expected_max": 1.0,
     "scorers": {"tier_match": true, "score_in_range": true},
     "latency_ms": 0, "error": null}
  ],
  "mlflow_url": "string or null"
}
```

The eval runner writes this file after every run, so the Evals screen needs no database.

## File-by-file change list

Every file below is new unless marked edit. Paths are relative to the repo root.

### Backend and tooling

| Path | Action | What it holds |
| --- | --- | --- |
| `pyproject.toml` | new | Project metadata, `python>=3.11`, pytest, mypy (strict) and ruff config |
| `requirements.txt` | edit | Add `fastapi`, `uvicorn`, `sse-starlette`, `mlflow`, `mcp`, `langchain`, `langchain-core`, plus `langchain-google-genai` |
| `requirements-dev.txt` | new | `pytest`, `pytest-asyncio`, `pytest-cov`, `respx`, `mypy`, `ruff` |
| `.env.example` | new | `LLM_PROVIDER`, `LLM_MODEL`, GOOGLE\_API\_KEY, `MLFLOW_TRACKING_URI`, `MLFLOW_UI_URL`, `DATA_MODE` |
| `Makefile` | new | Targets `dev`, `test`, `eval`, `lint` |
| `.gitignore` | edit | `.env`, `mlruns/`, `ui/node_modules/`, `ui/dist/` |
| `run.py` | edit | Add `--no-llm`, `--no-save`, `--out-dir`; call `service.analyze_gene` |
| `agent4target/service.py` | new | `analyze_gene` and `compare_genes` (see API contract) |
| `agent4target/llm.py` | new | `init_chat_model` wrapper with timeout, retry cap and structured output; returns `None` on failure so callers fall back. Also holds MockLLM, the scripted client used when LLM\_PROVIDER=mock |
| `agent4target/planner.py` | new | `plan_node`, prompt, and a `PlanDecision` model (`sources`, `reason`) |
| `agent4target/reflect.py` | new | `reflect_node`, a `ReflectDecision` model (`action`, `reason`, `sources`), the 2-round cap, and the LLM explanation. The explanation may only cite numbers present in the evidence bundle |
| `agent4target/orchestrator.py` | edit | Make this the single orchestrator; add `plan` and `reflect` nodes with a conditional edge back to `collect`; emit events; call the tracing hook |
| `agent4target/orchestrator_async.py` | edit or delete | Remove or re-export so only one orchestrator remains |
| `agent4target/explanation_agent.py` | edit | Keep as the deterministic fallback |
| `agent4target/tracing.py` | new | Call `mlflow.langchain.autolog()` when `MLFLOW_TRACKING_URI` is set |
| `agent4target/mcp_server.py` | new | FastMCP server with tools `score_target` and `compare_targets` |
| `agent4target/api.py` | new | FastAPI app implementing the API contract; serves `ui/dist` in production |

### Tests, evals and CI

| Path | Action | What it holds |
| --- | --- | --- |
| `tests/conftest.py` | new | Fixtures that load `results/*_evidence.json` and patch each agent’s `collect()`; a fake LLM client that returns scripted decisions |
| `tests/test_scoring.py` | new | Weighted score, missing-source weighting, HIGH/MEDIUM/LOW cut-offs at 0.65 and 0.35 |
| `tests/test_schemas.py` | new | Pydantic rejects scores outside 0–1 and unknown development levels |
| `tests/test_agents.py` | new | One mocked HTTP response per agent through `respx`, checking parsing |
| `tests/test_orchestrator.py` | new | Full graph on mocked data; gene not found; one agent times out; the run still finishes with warnings |
| `tests/test_planner_reflect.py` | new | Planner picks sources; reflect retries once then accepts; the retry cap stops the loop; LLM failure falls back |
| `tests/test_mcp_server.py` | new | Call both tools in-process and check the output against the schema |
| `tests/test_api.py` | new | FastAPI test client: each endpoint, the SSE event order, and the error shape |
| `evals/golden.jsonl` | new | 15–20 genes with expected tier and score range, including known drug targets, dark genes and one invalid symbol |
| `evals/scorers.py` | new | `tier_match`, `score_in_range`, `sources_sufficient`, `no_hallucinated_numbers` as `@scorer` functions, plus the `Correctness` and `Safety` judges |
| `evals/run_evals.py` | new | Runs `mlflow.genai.evaluate()`; flags `--offline` and `--live`; writes `evals/report.json` and exits non-zero below the accuracy threshold |
| `.github/workflows/ci.yml` | new | On push and pull request: ruff, mypy, `pytest --cov`, then `python evals/run_evals.py --offline`. A separate manual job runs the LLM judges |

### Frontend (`ui/`)

| Path | Action | What it holds |
| --- | --- | --- |
| `ui/package.json`, `vite.config.ts`, `tailwind.config.ts` | new | Vite + React + TypeScript + Tailwind; dev proxy `/api` to `localhost:8000` |
| `ui/src/lib/api.ts`, `lib/sse.ts`, `types.ts` | new | Typed fetch helpers, an `EventSource` wrapper, and types matching the API contract |
| `ui/src/pages/Analyze.tsx`, `Compare.tsx`, `Evals.tsx` | new | The three screens |
| `ui/src/components/RunTimeline.tsx`, `ScoreCard.tsx`, `SourceBars.tsx`, `EvidenceList.tsx`, `TierBadge.tsx`, `StatusChips.tsx`, `RecentRuns.tsx` | new | Components named in the UI plan |

### Docs

| Path | Action | What it holds |
| --- | --- | --- |
| `README.md` | edit | Fix the clone URL; quickstart; the architecture diagram; three ways to run (CLI, UI, MCP); the eval results table; CI badge; MCP config snippet; screenshots of the Analyze screen and the MLflow trace |

## Definition of done

Work top to bottom; tick each item only when its check passes.

- [ ] `pytest tests/ --cov` passes with no network and no LLM key set, and does not modify anything in `results/`.
- [ ] `ruff check .` and `mypy --strict agent4target` are clean.
- [ ] `python run.py BRCA1 --no-llm --no-save` prints a score and tier.
- [ ] With `LLM_PROVIDER=mock`, `python run.py EGFR` runs `plan` and `reflect` through the scripted client; with a Gemini key it does the same live; with no key it falls back and still finishes.
- [ ] The reflect loop never runs more than 2 extra rounds (covered by a test).
- [ ] `python evals/run_evals.py --offline` writes `evals/report.json` and exits 0; lowering a golden expectation makes it exit non-zero.
- [ ] With `MLFLOW_TRACKING_URI` set, a run shows nested spans for every graph node in the MLflow UI.
- [ ] The MCP server starts, lists `score_target` and `compare_targets`, and both return schema-valid output.
- [ ] `make dev` starts the API and the UI; the Analyze screen streams the timeline live and renders the result panel.
- [ ] The Compare and Evals screens work, and each handles its empty and error states.
- [ ] A gene with a failed source shows “no data” and a warning, not a zero.
- [ ] GitHub Actions is green on a fresh push.
- [ ] The README has the architecture diagram, the eval table with real numbers from a real run, and both screenshots.

## LLM provider

The agent uses Gemini through langchain-google-genai, with the key in GOOGLE\_API\_KEY. Build in two stages:

1. **Mock first.** Implement `MockLLM`, a scripted client that returns fixed planner and reflect decisions. Run all tests, the code-scorer evals and the UI with `LLM_PROVIDER=mock`. The whole agent loop works with no key and no network.
2. **Then Gemini.** Put the key in a local `.env`, set `LLM_PROVIDER=google_genai`, and set `LLM_MODEL` to a current Flash-class model from Google AI Studio. Do a live run for the MLflow trace screenshot and the final eval numbers.

Free-tier keys can have low rate limits. The LLM client must retry with backoff, and `evals/run_evals.py` must run cases one at a time with a configurable delay.

The LLM judges (`Correctness`, `Safety`) must also run on Gemini. Check the MLflow docs for whether the built-in judges accept a Gemini model; if not, wrap the same `llm.py` client in custom scorers.

## Sources

- [Tracing and Evaluating a LangGraph Agent — MLflow cookbook](https://mlflow.org/cookbook/langgraph-agent/)
- [Evaluation harness — `mlflow.genai.evaluate()`](https://docs.databricks.com/aws/mlflow3/genai/eval-monitor/concepts/eval-harness)
- [Develop code-based scorers](https://docs.databricks.com/gcp/en/mlflow3/genai/eval-monitor/custom-scorer-dev-workflow)
- [Predefined LLM judge scorers](https://learn.microsoft.com/azure/databricks/mlflow3/genai/eval-monitor/predefined-judge-scorers)

## Decisions (Dec 20, 2026)

These were agreed after the first read-through and **supersede** the sections above where they conflict.

### Phase 0 (added): repo hygiene, before Phase 1

1. **Delete `agent4target/orchestrator_async.py`.** First confirm that nothing imports or references it: `run.py`, any module, tests, and any README example (`grep -rn orchestrator_async .`). Do the delete as its **own commit** so it is easy to undo. `orchestrator.py` stays the single orchestrator.
2. **Fix the Python 3.11 syntax error** in `scoring_agent.py` (f-string reusing the same quote type, valid only on 3.12+), so `run.py` imports on 3.11.
3. **Move fixtures to `tests/fixtures/`.**
   - Tests and evals read only from `tests/fixtures/`, so they can never touch `results/`.
   - Delete `results/brca1.json` once confirmed stale. `brca1_evidence.json` holds the same gene in the current format.
   - Re-record EGFR **only if** the existing file is actually broken or incomplete. As of today `egfr_evidence.json` has no `scoring_result` and its `score_breakdown` holds weights, not scores. Confirm whether the evidence slots themselves are usable before deciding.
   - Recording needs the live APIs, so **the user runs it on their own machine** (the review sandbox blocks those hosts). Make it a **separate commit** and note the recording date in the fixtures folder (e.g. `tests/fixtures/README.md`). **Nobody hand-edits fixture values.**
   - Fixture-based tests re-score from stored evidence and never compare against a stored `aggregate_score`.
4. **`results/` stays the output location for runs.** The UI's "Recent runs" reads it. Add it to `.gitignore`, except one or two committed sample runs.

### `gene_not_found`

- Return `gene_not_found` (404) **only when gene resolution definitively finds no such gene.**
- If the resolver cannot be reached, that is **not** "not found". Return a bundle with a warning, or a distinct "upstream unavailable" error (add a code to the error table; it is not `internal`).
- The CLI keeps its current warn behaviour (Open Targets skipped, score 0.000, warning).
- The golden set includes one invalid symbol that expects `gene_not_found`.
- Resolution must match the symbol exactly (e.g. `scope=symbol`), so a garbage symbol cannot fuzzy-match a real gene.
- Over SSE, an HTTP status cannot be sent once the stream has started, so there the code travels in the `error` event.

### Offline fixtures mode

- `DATA_MODE=live` (default) or `DATA_MODE=fixtures`.
- In fixtures mode **only genes with a recorded fixture work: BRCA1, EGFR, KRAS, TP53.** Any other gene returns a clear **"no fixture for this gene"** error (distinct code, e.g. `no_fixture`), never made-up data.
- `/api/health` reports the mode (`fixtures`), and the UI shows a banner.
- Fixtures mode serves from `tests/fixtures/`, never from `results/`.

### LLM status for the mock provider

- `/api/health` returns `llm: {enabled: true, provider: "mock", model: "scripted"}`.
- The UI chip reads **"LLM: mock (scripted)"**, so nobody mistakes it for a live model.
- The "Use LLM agent" toggle is enabled for `mock`; for `google_genai` it is enabled only when `GOOGLE_API_KEY` is set.

### Open conflict to resolve before Phase 4

The fixtures-mode rule above limits offline data to four genes, but the spec asks for a 15–20 gene golden set run by `python evals/run_evals.py --offline` in CI, and that set includes dark genes and an invalid symbol. These do not fit as written. Options:

- **(a)** Offline evals run only the four fixture genes plus the invalid symbol. The invalid symbol needs a mocked resolver (via `respx`) that returns no hits, since fixtures mode would otherwise say `no_fixture`, not `gene_not_found`.
- **(b)** Record more fixtures (dark genes etc.) on the user's machine. This widens the fixtures-mode gene list, which contradicts "only BRCA1, EGFR, KRAS, TP53".
- **(c)** Split the golden set: a small offline subset (CI, every push) and a larger live subset (`--live`, manual).

Undecided. Recommendation: (c).


### Phase 5 (added Dec 21, 2026): errors and resolution

- `gene_not_found` (404) is raised when MyGene answers (`scope=symbol`, exact symbol match) and has no such gene. No source is queried. An unreachable resolver stays a warning on the bundle. The CLI passes `raise_not_found=False` and keeps its warn behaviour.
- Error codes beyond the original three, all in the single `{"error": {"code", "message"}}` shape: `no_fixture` (404, fixtures mode and an unrecorded gene), `result_not_found` (404, `/api/results/{gene}`), `no_eval_report` (404, `/api/evals/latest`), plus `not_found` and `method_not_allowed` for unknown routes.
- `/api/analyze/stream` always answers 200; every failure, including `invalid_input`, is an `error` event with these codes. `/api/compare` fails the whole request when any gene is unknown (404 `gene_not_found`) or unrecorded (404 `no_fixture`).
- A finished stream run is cached to `results/<gene>_evidence.json` (override with `RESULTS_DIR`), which feeds `/api/results`.

## Known issues

- **`n_papers_analyzed` is 0 in `literature_evidence`** while that evidence's `metadata.openalex_papers_analyzed` records how many papers were analysed (10 in `tests/fixtures/egfr_evidence.json`). Cosmetic: the scoring uses `n_publications`, not this field. The field is left as it is, and **the UI must not display it**. Show `n_publications` instead.
