"""The FastAPI app, driven through the in-process test client (no sockets, no real LLM)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent4target import api as api_module
from agent4target.api import create_app
from agent4target.orchestrator import MYGENE_URL
from tests.conftest import load_fixture

MockMygene = Callable[[str, str | None], None]
PatchAgents = Callable[..., dict[str, list[Any]]]

SOURCES = ["open_targets", "pharos", "depmap", "pubmed"]
REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    return tmp_path / "results"


@pytest.fixture
def client(results_dir: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(results_dir=results_dir, eval_report=tmp_path / "report.json",
                                 ui_dist=tmp_path / "no-ui"))


@pytest.fixture
def fixtures_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")


@pytest.fixture
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")


def sse(response: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into (event, data) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if name is not None and data is not None:
            events.append((name, json.loads(data)))
    return events


def stream(client: TestClient, gene: str, **params: Any) -> list[tuple[str, dict[str, Any]]]:
    response = client.get("/api/analyze/stream", params={"gene": gene, **params})
    assert response.status_code == 200, "a stream always answers 200"
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse(response)


def names(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [n for n, _ in events]


def assert_error_shape(response: httpx.Response, code: str, status: int) -> None:
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]


# ── /api/health ───────────────────────────────────────────────────────────────


def test_health_defaults(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_MODE", raising=False)
    monkeypatch.delenv("MLFLOW_UI_URL", raising=False)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"mode": "live", "llm": None, "mlflow_ui_url": None,
                               "mlflow_experiment_id": None}


def test_health_reports_fixtures_mode_mock_llm_and_mlflow_url(
    client: TestClient, fixtures_mode: None, mock_llm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_UI_URL", "http://localhost:5000")
    assert client.get("/api/health").json() == {
        "mode": "fixtures",
        "llm": {"enabled": True, "provider": "mock", "model": "scripted"},
        "mlflow_ui_url": "http://localhost:5000",
        "mlflow_experiment_id": None,
    }


def test_health_reports_the_mlflow_experiment_id_when_tracing_is_on(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_module, "experiment_id", lambda: "7")
    assert client.get("/api/health").json()["mlflow_experiment_id"] == "7"


def test_health_google_llm_is_disabled_without_a_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert client.get("/api/health").json()["llm"]["enabled"] is False


# ── /api/analyze/stream ───────────────────────────────────────────────────────


def test_stream_with_the_mock_llm_emits_the_specified_events_in_order(
    client: TestClient, fixtures_mode: None, mock_llm: None
) -> None:
    events = stream(client, "egfr", use_llm="true")
    got = names(events)

    assert got[0] == "run_start" and events[0][1] == {"gene": "EGFR", "use_llm": True}
    assert got[-1] == "result" and got.count("result") == 1 and "error" not in got

    starts = [d["step"] for n, d in events if n == "step_start"]
    ends = [d["step"] for n, d in events if n == "step_end"]
    assert starts == ["resolve", "plan", "collect", "score", "reflect", "explain"]
    assert ends == starts
    for n, d in events:
        if n == "step_start":
            assert set(d) == {"step", "round"} and d["round"] >= 1
        if n == "step_end":
            assert set(d) == {"step", "duration_ms", "summary"}

    # Each step's start comes before its events and its end; steps never interleave.
    order = [(n, d.get("step")) for n, d in events if n in {"step_start", "step_end"}]
    assert order == [(kind, s) for s in starts for kind in ("step_start", "step_end")]

    plan = next(d for n, d in events if n == "plan")
    assert set(plan) == {"sources", "reason"} and set(plan["sources"]) == set(SOURCES)
    assert got.index("plan") > got.index("step_start") and got.index("plan") < got.index(
        "step_end", got.index("plan"))

    results = [d for n, d in events if n == "source_result"]
    assert [r["source"] for r in results].count("open_targets") == 1
    assert {r["source"] for r in results} == set(SOURCES)
    assert all(set(r) == {"source", "status", "duration_ms", "message"} for r in results)
    assert {r["status"] for r in results} == {"ok"}

    reflect = next(d for n, d in events if n == "reflect")
    assert set(reflect) == {"action", "reason", "sources"} and reflect["action"] == "accept"
    assert got.index("plan") < got.index("source_result") < got.index("reflect")

    result = events[-1][1]
    assert set(result) == {"bundle", "tier", "trace_id"}
    assert result["trace_id"] is None  # tracing is off here
    assert result["tier"] == "HIGH"
    assert result["bundle"]["target_symbol"] == "EGFR"
    assert result["bundle"]["aggregate_score"] is not None


def test_stream_without_the_llm_has_no_plan_or_reflect(
    client: TestClient, fixtures_mode: None, mock_llm: None
) -> None:
    events = stream(client, "KRAS", use_llm="false")
    got = names(events)
    assert events[0][1] == {"gene": "KRAS", "use_llm": False}
    assert "plan" not in got and "reflect" not in got
    assert [d["step"] for n, d in events if n == "step_start"] == [
        "resolve", "collect", "score", "explain"]
    assert got[-1] == "result"
    assert {d["source"] for n, d in events if n == "source_result"} == set(SOURCES)


def test_stream_result_carries_the_trace_id_when_there_is_one(
    client: TestClient, fixtures_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_module, "last_trace_id", lambda: "tr-abc123")
    events = stream(client, "TP53", use_llm="false")
    assert events[-1][1]["trace_id"] == "tr-abc123"


def test_stream_caches_the_run_for_the_recent_runs_list(
    client: TestClient, fixtures_mode: None, results_dir: Path
) -> None:
    stream(client, "EGFR", use_llm="false")
    assert (results_dir / "egfr_evidence.json").is_file()
    listed = client.get("/api/results").json()
    assert [r["gene"] for r in listed] == ["EGFR"]


def test_stream_gene_not_found_is_an_error_event_on_a_200(
    client: TestClient, mock_mygene: MockMygene, patch_agents: PatchAgents, results_dir: Path
) -> None:
    mock_mygene("ZZZNOTAGENE9", None)
    calls = patch_agents("BRCA1")
    events = stream(client, "ZZZNOTAGENE9", use_llm="false")

    assert names(events)[0] == "run_start" and names(events)[-1] == "error"
    assert "result" not in names(events)
    code = events[-1][1]
    assert set(code) == {"code", "message"} and code["code"] == "gene_not_found"
    assert all(not c for c in calls.values()), "no source is queried for a gene that is not real"
    assert not results_dir.exists() or not list(results_dir.iterdir())


def test_stream_alias_is_gene_not_found_and_names_the_official_symbol(
    client: TestClient, patch_agents: PatchAgents
) -> None:
    import respx

    with respx.mock(assert_all_called=False) as router:
        router.get(MYGENE_URL).mock(return_value=httpx.Response(
            200, json={"hits": [{"symbol": "ERBB2", "ensembl": {"gene": "ENSG00000141736"}}]}))
        patch_agents("BRCA1")
        events = stream(client, "HER2", use_llm="false")
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "gene_not_found" and "ERBB2" in events[-1][1]["message"]


def test_stream_unreachable_resolver_is_a_warning_not_gene_not_found(
    client: TestClient, patch_agents: PatchAgents
) -> None:
    import respx

    with respx.mock(assert_all_called=False) as router:
        router.get(MYGENE_URL).mock(side_effect=httpx.ConnectError("down"))
        patch_agents("BRCA1")
        events = stream(client, "BRCA1", use_llm="false")
    assert names(events)[-1] == "result"
    errors = events[-1][1]["bundle"]["errors"]
    assert any("Gene resolution failed" in e for e in errors)
    skipped = [d for n, d in events if n == "source_result" and d["status"] == "skipped"]
    assert [d["source"] for d in skipped] == ["open_targets"]


def test_stream_invalid_symbol_is_an_error_event(client: TestClient) -> None:
    events = stream(client, "BAD;SYMBOL")
    assert names(events) == ["run_start", "error"]
    assert events[-1][1]["code"] == "invalid_input"


def test_stream_without_a_gene_is_an_invalid_input_event(client: TestClient) -> None:
    events = sse(client.get("/api/analyze/stream"))
    assert events[-1] == ("error", {"code": "invalid_input", "message": events[-1][1]["message"]})


def test_stream_unknown_gene_in_fixtures_mode_is_no_fixture(
    client: TestClient, fixtures_mode: None
) -> None:
    events = stream(client, "ABCD1")
    assert names(events)[-1] == "error"
    assert events[-1][1]["code"] == "no_fixture"
    assert "ABCD1" in events[-1][1]["message"]


def test_stream_unexpected_failure_is_internal_and_leaks_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("secret database password")

    monkeypatch.setattr(api_module.service, "analyze_gene", boom)
    events = stream(client, "EGFR")
    assert events[-1][0] == "error" and events[-1][1]["code"] == "internal"
    assert "secret" not in events[-1][1]["message"]


def test_fixtures_mode_never_reads_results(
    client: TestClient, fixtures_mode: None, results_dir: Path
) -> None:
    """A tampered cached run must not influence what fixtures mode serves."""
    results_dir.mkdir()
    tampered = load_fixture("EGFR").model_copy(update={"aggregate_score": 0.011})
    (results_dir / "egfr_evidence.json").write_text(tampered.model_dump_json())
    events = stream(client, "EGFR", use_llm="false")
    assert events[-1][1]["bundle"]["aggregate_score"] > 0.5


# ── /api/compare ──────────────────────────────────────────────────────────────


def test_compare_ranks_genes_best_first(client: TestClient, fixtures_mode: None) -> None:
    response = client.post("/api/compare", json={"genes": ["egfr", "TP53", "KRAS"]})
    assert response.status_code == 200
    rows = response.json()["results"]
    assert [r["gene"] for r in rows] == ["TP53", "KRAS", "EGFR"]
    assert set(rows[0]) == {"gene", "tier", "aggregate_score", "genetic_score",
                            "druggability_score", "dependency_score", "literature_score",
                            "errors"}
    scores = [r["aggregate_score"] for r in rows]
    assert scores == sorted(scores, reverse=True)


def test_compare_needs_two_to_six_distinct_genes(client: TestClient, fixtures_mode: None) -> None:
    for genes in (["EGFR"], ["EGFR", "egfr"], ["A1", "B2", "C3", "D4", "E5", "F6", "G7"]):
        assert_error_shape(client.post("/api/compare", json={"genes": genes}),
                           "invalid_input", 422)


def test_compare_bad_body_uses_the_error_shape(client: TestClient) -> None:
    assert_error_shape(client.post("/api/compare", json={"genes": "EGFR"}), "invalid_input", 422)
    assert_error_shape(client.post("/api/compare", json={}), "invalid_input", 422)


def test_compare_invalid_symbol_is_invalid_input(client: TestClient) -> None:
    assert_error_shape(client.post("/api/compare", json={"genes": ["EGFR", "BAD;SYMBOL"]}),
                       "invalid_input", 422)


def test_compare_unrecorded_gene_in_fixtures_mode_is_no_fixture(
    client: TestClient, fixtures_mode: None
) -> None:
    assert_error_shape(client.post("/api/compare", json={"genes": ["EGFR", "ABCD1"]}),
                       "no_fixture", 404)


def test_compare_unknown_gene_is_a_404_gene_not_found(
    client: TestClient, mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRCA1", "ENSG00000012048")
    mock_mygene("NOTAGENE", None)
    patch_agents("BRCA1")
    response = client.post("/api/compare", json={"genes": ["BRCA1", "NOTAGENE"]})
    assert_error_shape(response, "gene_not_found", 404)


# ── /api/results ──────────────────────────────────────────────────────────────


def write_result(directory: Path, gene: str, when: datetime, score: float) -> None:
    directory.mkdir(exist_ok=True)
    bundle = load_fixture(gene).model_copy(update={"aggregate_score": score, "created_at": when,
                                                   "completed_at": when})
    (directory / f"{gene.lower()}_evidence.json").write_text(bundle.model_dump_json())


def test_results_lists_only_evidence_files_newest_first(
    client: TestClient, results_dir: Path
) -> None:
    now = datetime(2026, 12, 20, 12, 0, 0)
    write_result(results_dir, "EGFR", now - timedelta(hours=2), 0.724)
    write_result(results_dir, "TP53", now, 0.96)
    write_result(results_dir, "KRAS", now - timedelta(hours=1), 0.2)
    (results_dir / "sample_egfr.json").write_text(load_fixture("BRCA1").model_dump_json())
    (results_dir / "notes.json").write_text("{}")
    (results_dir / "broken_evidence.json").write_text("not json")
    (results_dir / ".gitkeep").write_text("")

    rows = client.get("/api/results").json()
    assert [r["gene"] for r in rows] == ["TP53", "KRAS", "EGFR"]
    assert rows[0] == {"gene": "TP53", "aggregate_score": 0.96, "tier": "HIGH",
                       "created_at": "2026-12-20T12:00:00Z"}
    assert rows[1]["tier"] == "LOW"


def test_results_is_empty_when_there_is_no_directory(client: TestClient) -> None:
    assert client.get("/api/results").json() == []


def test_result_by_gene_returns_the_cached_bundle(client: TestClient, results_dir: Path) -> None:
    write_result(results_dir, "EGFR", datetime(2026, 12, 20), 0.724)
    response = client.get("/api/results/egfr")
    assert response.status_code == 200
    assert response.json()["target_symbol"] == "EGFR"
    assert response.json()["aggregate_score"] == 0.724


def test_result_for_an_unknown_gene_is_a_404_in_the_error_shape(client: TestClient) -> None:
    assert_error_shape(client.get("/api/results/EGFR"), "result_not_found", 404)


@pytest.mark.parametrize("gene", ["BAD;SYMBOL", "..", "a%2Fb", "x" * 40])
def test_result_with_a_bad_symbol_is_invalid_input(client: TestClient, gene: str) -> None:
    response = client.get(f"/api/results/{gene}")
    assert response.status_code in {404, 422}
    assert set(response.json()["error"]) == {"code", "message"}
    if response.status_code == 422:
        assert response.json()["error"]["code"] == "invalid_input"


def test_result_never_serves_files_outside_the_results_directory(
    client: TestClient, results_dir: Path, tmp_path: Path
) -> None:
    results_dir.mkdir()
    (tmp_path / "secret_evidence.json").write_text('{"leak": true}')
    for gene in ("..%2Fsecret", "%2E%2E%2Fsecret"):
        assert "leak" not in client.get(f"/api/results/{gene}").text


# ── /api/evals/latest ─────────────────────────────────────────────────────────


def test_evals_latest_returns_the_report(client: TestClient, tmp_path: Path) -> None:
    report = {"run_id": "r1", "mode": "offline", "summary": {"n_cases": 1}, "cases": []}
    (tmp_path / "report.json").write_text(json.dumps(report))
    assert client.get("/api/evals/latest").json() == report


def test_evals_latest_is_404_when_missing(client: TestClient) -> None:
    response = client.get("/api/evals/latest")
    assert_error_shape(response, "no_eval_report", 404)
    assert "run_evals.py" in response.json()["error"]["message"]


def test_evals_latest_reads_the_committed_report_by_default() -> None:
    default = TestClient(create_app())
    response = default.get("/api/evals/latest")
    assert response.status_code == 200
    assert {"run_id", "mode", "summary", "cases"} <= set(response.json())


def test_evals_latest_unreadable_report_is_internal(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text("{ not json")
    assert_error_shape(client.get("/api/evals/latest"), "internal", 500)


# ── Errors, CORS and the UI ───────────────────────────────────────────────────


def test_unknown_routes_and_methods_use_the_error_shape(client: TestClient) -> None:
    assert_error_shape(client.get("/api/nope"), "not_found", 404)
    assert_error_shape(client.post("/api/health"), "method_not_allowed", 405)


def test_unexpected_exceptions_become_internal_errors(
    results_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(api_module.service, "compare_genes", boom)
    local = TestClient(create_app(results_dir=results_dir), raise_server_exceptions=False)
    response = local.post("/api/compare", json={"genes": ["EGFR", "KRAS"]})
    assert_error_shape(response, "internal", 500)
    assert "secret" not in response.text


def test_cors_allows_local_dev_origins_only(client: TestClient) -> None:
    for origin in ("http://localhost:5173", "http://127.0.0.1:3000"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    for origin in ("https://evil.example", "http://localhost.evil.example"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_for_compare(client: TestClient) -> None:
    response = client.options("/api/compare", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_ui_dist_is_served_when_it_exists(results_dir: Path, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>TargetScout UI</html>")
    served = TestClient(create_app(results_dir=results_dir, ui_dist=dist))
    assert "TargetScout UI" in served.get("/").text
    assert served.get("/api/health").json()["mode"] in {"live", "fixtures"}  # API not shadowed


def test_ui_client_routes_fall_back_to_index_but_missing_assets_do_not(
    results_dir: Path, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>TargetScout UI</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    served = TestClient(create_app(results_dir=results_dir, ui_dist=dist))
    for route in ("/compare", "/evals", "/compare/anything"):
        assert "TargetScout UI" in served.get(route).text, route  # reload / shared link works
    assert served.get("/assets/app.js").text == "console.log(1)"
    assert_error_shape(served.get("/assets/missing.js"), "not_found", 404)
    assert_error_shape(served.get("/api/nope"), "not_found", 404)  # the API is never shadowed


def test_without_ui_dist_the_root_is_a_404_in_the_error_shape(client: TestClient) -> None:
    assert_error_shape(client.get("/"), "not_found", 404)


# ── Timestamps are UTC with a Z ───────────────────────────────────────────────

Z_STAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z"


def test_every_bundle_timestamp_in_the_stream_result_is_utc_with_a_z(
    client: TestClient, fixtures_mode: None
) -> None:
    import re

    bundle = stream(client, "EGFR", use_llm="false")[-1][1]["bundle"]
    stamps = [bundle["created_at"], bundle["completed_at"]]
    for slot in ("genetic_evidence", "druggability_evidence", "dependency_evidence",
                 "literature_evidence"):
        stamps.append(bundle[slot]["retrieved_at"])
    assert all(re.fullmatch(Z_STAMP, s) for s in stamps), stamps


def test_a_cached_result_and_the_results_list_use_the_same_z_form(
    client: TestClient, results_dir: Path
) -> None:
    import re

    write_result(results_dir, "EGFR", datetime(2026, 12, 20, 9, 30), 0.724)  # naive input
    cached = client.get("/api/results/EGFR").json()
    assert re.fullmatch(Z_STAMP, cached["created_at"])
    assert re.fullmatch(Z_STAMP, cached["completed_at"])
    assert client.get("/api/results").json()[0]["created_at"] == "2026-12-20T09:30:00Z"
