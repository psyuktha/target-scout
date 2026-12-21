"""
FastAPI app: the HTTP face of the shared service layer (see BUILD_SPEC.md, "API contract").

    uvicorn agent4target.api:app --reload      # or: make api

Endpoints: GET /api/health, GET /api/analyze/stream (SSE), POST /api/compare, GET /api/results,
GET /api/results/{gene}, GET /api/evals/latest. Everything else is served from ui/dist when it
exists.

Every error has one shape, {"error": {"code": ..., "message": ...}}:

    gene_not_found      404  the resolver answered and no gene has this exact symbol
    no_fixture          404  DATA_MODE=fixtures and the gene was never recorded
    result_not_found    404  no cached run for this gene
    no_eval_report      404  evals/report.json does not exist yet
    invalid_input       422  malformed gene symbol, gene list or request body
    internal            500  anything unexpected (details are logged, not sent)

A run where some sources fail is not an error: it returns a bundle with `errors` filled in. An
unreachable gene resolver is the same: a warning on the bundle, never "not found".

Over SSE an HTTP status cannot be sent once the stream has started, and EventSource cannot read
error bodies anyway, so /api/analyze/stream always answers 200 and reports failures as an
`error` event carrying the same codes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

from . import service
from .env import load_env
from .fixtures import NoFixtureError, data_mode
from .llm import llm_status
from .schemas import EvidenceBundle, GeneSummary, iso_z
from .symbols import GeneNotFoundError, InvalidInputError, normalize_gene
from .tracing import enable_tracing, experiment_id, last_trace_id

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_EVAL_REPORT = REPO_ROOT / "evals" / "report.json"
DEFAULT_UI_DIST = REPO_ROOT / "ui" / "dist"

# Dev servers on this machine only (Vite is :5173); never a wildcard.
LOCAL_ORIGIN = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

_STATUS_FOR_CODE = {
    "gene_not_found": 404,
    "no_fixture": 404,
    "result_not_found": 404,
    "no_eval_report": 404,
    "invalid_input": 422,
    "internal": 500,
}
_SYMBOL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,29}")


class SPAStaticFiles(StaticFiles):
    """
    Serve the built UI. A path that is not a file (/compare, /evals: client-side routes) gets
    index.html so a reload or a shared link works. Missing assets (anything with an extension)
    and anything under /api stay real 404s.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path.startswith("api/") or "." in Path(path).name:
                raise
            return await super().get_response("index.html", scope)


class ApiError(Exception):
    """An error with one of the codes above; rendered as the single error shape."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = _STATUS_FOR_CODE[code]


def classify(exc: BaseException) -> ApiError:
    """Map a service-layer exception to an ApiError. Unknown exceptions become `internal`."""
    if isinstance(exc, ApiError):
        return exc
    if isinstance(exc, GeneNotFoundError):
        return ApiError("gene_not_found", str(exc))
    if isinstance(exc, NoFixtureError):
        return ApiError("no_fixture", str(exc))
    if isinstance(exc, InvalidInputError):
        return ApiError("invalid_input", str(exc))
    logger.exception("unexpected error", exc_info=exc)
    return ApiError("internal", "Internal error; see the server log")


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


class CompareRequest(BaseModel):
    genes: list[str]
    use_llm: bool = Field(default=False)


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, default=str)}


def create_app(
    results_dir: Path | None = None,
    eval_report: Path | None = None,
    ui_dist: Path | None = None,
) -> FastAPI:
    """Build the app. Paths default to the repo's results/, evals/report.json and ui/dist."""
    results = Path(results_dir or os.environ.get("RESULTS_DIR") or DEFAULT_RESULTS_DIR)
    report_path = Path(eval_report or os.environ.get("EVALS_REPORT") or DEFAULT_EVAL_REPORT)
    dist = ui_dist if ui_dist is not None else DEFAULT_UI_DIST

    enable_tracing()  # so the experiment id is known before the first run

    app = FastAPI(title="TargetScout API", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOCAL_ORIGIN,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    # ── One error shape ──────────────────────────────────────────────────────

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = f"{where}: {first.get('msg', 'invalid request')}" if where else "invalid request"
        return JSONResponse(error_body("invalid_input", message), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "internal")
        return JSONResponse(error_body(code, str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        err = classify(exc)
        return JSONResponse(error_body(err.code, err.message), status_code=err.status)

    # ── Endpoints ────────────────────────────────────────────────────────────

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "mode": data_mode(),
            "llm": llm_status(),
            "mlflow_ui_url": os.environ.get("MLFLOW_UI_URL", "").strip() or None,
            "mlflow_experiment_id": experiment_id(),
        }

    @app.get("/api/analyze/stream")
    async def analyze_stream(gene: str = "", disease: str | None = None,
                             use_llm: bool = True) -> EventSourceResponse:
        return EventSourceResponse(_stream(gene, disease, use_llm, results), ping=15)

    @app.post("/api/compare")
    async def compare(request: CompareRequest) -> dict[str, list[GeneSummary]]:
        try:
            rows = await service.compare_genes(request.genes, use_llm=request.use_llm)
        except Exception as e:  # noqa: BLE001
            raise classify(e) from e
        return {"results": rows}

    @app.get("/api/results")
    async def list_results() -> list[dict[str, Any]]:
        rows: list[tuple[datetime, dict[str, Any]]] = []
        for path in sorted(results.glob("*_evidence.json")):
            try:
                bundle = EvidenceBundle.model_validate_json(path.read_text())
            except (OSError, ValueError):
                logger.warning("skipping unreadable result file %s", path.name)
                continue
            stamp = bundle.completed_at or bundle.created_at
            rows.append((stamp, {
                "gene": bundle.target_symbol,
                "aggregate_score": bundle.aggregate_score,
                "tier": bundle.tier(),
                "created_at": iso_z(stamp, "seconds"),
            }))
        rows.sort(key=lambda r: (r[0], r[1]["gene"]), reverse=True)
        return [row for _, row in rows]

    @app.get("/api/results/{gene}")
    async def get_result(gene: str) -> dict[str, Any]:
        if not _SYMBOL.fullmatch(gene):  # also keeps path tricks out of the file name
            raise ApiError("invalid_input", f"Invalid gene symbol: {gene!r}")
        path = results / f"{normalize_gene(gene).lower()}_evidence.json"
        if not path.is_file():
            raise ApiError("result_not_found", f"No cached run for {gene.upper()}")
        try:
            payload: dict[str, Any] = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            raise ApiError("internal", f"Cached run for {gene.upper()} is unreadable") from e
        return payload

    @app.get("/api/evals/latest")
    async def latest_eval() -> dict[str, Any]:
        if not report_path.is_file():
            raise ApiError("no_eval_report",
                           "No eval report yet. Run `python evals/run_evals.py`.")
        try:
            report: dict[str, Any] = json.loads(report_path.read_text())
        except (OSError, ValueError) as e:
            raise ApiError("internal", "The eval report is unreadable") from e
        return report

    # The UI, when it has been built. Mounted last so it never shadows /api.
    if dist.is_dir():
        app.mount("/", SPAStaticFiles(directory=dist, html=True), name="ui")
    return app


async def _stream(
    gene: str, disease: str | None, use_llm: bool, results_dir: Path
) -> AsyncIterator[dict[str, str]]:
    """Run one analysis and yield its progress events, ending with `result` or `error`."""
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    try:
        shown = normalize_gene(gene)
    except InvalidInputError:
        shown = gene.strip()
    yield _sse("run_start", {"gene": shown, "use_llm": use_llm})

    def emit(event: str, data: dict[str, Any]) -> None:
        queue.put_nowait((event, data))

    async def run() -> EvidenceBundle:
        try:
            return await service.analyze_gene(gene, disease=disease, use_llm=use_llm, emit=emit)
        finally:
            queue.put_nowait(None)

    task = asyncio.ensure_future(run())
    try:
        while (item := await queue.get()) is not None:
            yield _sse(*item)
        try:
            bundle = task.result()
        except Exception as e:  # noqa: BLE001
            err = classify(e)
            yield _sse("error", {"code": err.code, "message": err.message})
            return
        _save(bundle, results_dir)
        yield _sse("result", {
            "bundle": bundle.model_dump(mode="json"),
            "tier": bundle.tier(),
            "trace_id": last_trace_id(),
        })
    finally:
        if not task.done():  # the client went away mid-run
            task.cancel()


def _save(bundle: EvidenceBundle, results_dir: Path) -> None:
    """Cache a finished run for the Recent runs list. Best effort: never fails the response."""
    if bundle.status.value == "failed":
        return
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"{bundle.target_symbol.lower()}_evidence.json").write_text(
            bundle.model_dump_json(indent=2)
        )
    except OSError:
        logger.warning("could not cache the run for %s", bundle.target_symbol)


load_env()  # .env, without overriding real environment variables
app = create_app()
