"""Full graph on mocked data, failure handling, the service layer, and the run.py CLI."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

import run
from agent4target import service
from agent4target.agents.pharos import PharosAgent
from agent4target.agents.pubmed import PUBMED_BASE_URL, PubMedAgent
from agent4target.orchestrator import MYGENE_URL, Orchestrator
from agent4target.schemas import GeneSummary, PipelineStatus
from agent4target.scoring_agent import ScoringAgent
from agent4target.symbols import GeneNotFoundError
from tests.conftest import FIXTURE_DIR, load_fixture

MockMygene = Callable[[str, str | None], None]
PatchAgents = Callable[..., dict[str, list[Any]]]

BRCA1_ENSEMBL = "ENSG00000012048"


# --- happy path ------------------------------------------------------------------------


async def test_full_graph_on_mocked_data(mock_mygene: MockMygene, patch_agents: PatchAgents) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    calls = patch_agents("BRCA1")

    bundle = await Orchestrator().run("BRCA1")

    assert bundle.status is PipelineStatus.DONE
    assert bundle.target_ensembl_id == BRCA1_ENSEMBL
    assert bundle.is_complete()
    assert bundle.errors == []
    assert bundle.aggregate_score is not None and 0.0 < bundle.aggregate_score <= 1.0
    assert bundle.tier() == "HIGH"
    assert bundle.explanation is not None
    assert bundle.completed_at is not None
    # Open Targets got the resolved Ensembl ID.
    assert calls["open_targets"][0]["ensembl_id"] == BRCA1_ENSEMBL


async def test_run_normalises_symbol(mock_mygene: MockMygene, patch_agents: PatchAgents) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")
    bundle = await Orchestrator().run("  brca1 ")
    assert bundle.target_symbol == "BRCA1"


async def test_progress_events_in_order(mock_mygene: MockMygene, patch_agents: PatchAgents) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")
    events: list[tuple[str, dict[str, Any]]] = []

    await Orchestrator().run("BRCA1", emit=lambda name, data: events.append((name, data)))

    steps = [(n, d) for n, d in events if n in ("step_start", "step_end")]
    assert [(n, d["step"]) for n, d in steps] == [
        ("step_start", "resolve"),
        ("step_end", "resolve"),
        ("step_start", "collect"),
        ("step_end", "collect"),
        ("step_start", "score"),
        ("step_end", "score"),
        ("step_start", "explain"),
        ("step_end", "explain"),
    ]
    ends = [d for n, d in steps if n == "step_end"]
    assert all(isinstance(d["duration_ms"], int) and d["duration_ms"] >= 0 for d in ends)
    assert next(d for d in ends if d["step"] == "collect")["summary"] == "4/4 sources returned data"
    assert all(d["round"] == 1 for n, d in steps if n == "step_start")

    # One source_result per source, all reported while the collect step is open.
    results = {d["source"]: d for n, d in events if n == "source_result"}
    assert set(results) == {"open_targets", "pharos", "depmap", "pubmed"}
    assert all(r["status"] == "ok" and r["message"] == "" for r in results.values())
    names = [n for n, _ in events]
    assert names.index("step_start") < names.index("source_result") < names.index("step_end", 2)
    # use_llm is off, so there are no plan or reflect events.
    assert {"plan", "reflect"}.isdisjoint(names)


async def test_failing_emit_callback_does_not_break_the_run(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")

    def broken(name: str, data: dict[str, Any]) -> None:
        raise RuntimeError("listener exploded")

    bundle = await Orchestrator().run("BRCA1", emit=broken)
    assert bundle.status is PipelineStatus.DONE


# --- failure handling ------------------------------------------------------------------


async def test_gene_not_found_skips_open_targets_with_warning(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    """Resolution finds nothing: Open Targets is skipped, the other sources still run."""
    mock_mygene("BRCA1", None)
    calls = patch_agents("BRCA1")

    bundle = await Orchestrator().run("BRCA1", raise_not_found=False)

    assert calls["open_targets"] == []
    assert bundle.genetic_evidence is None
    assert any("Open Targets skipped" in e for e in bundle.errors)
    assert bundle.n_sources() == 3
    assert bundle.aggregate_score is not None and bundle.aggregate_score > 0.0
    assert bundle.status is PipelineStatus.DONE


async def test_unknown_gene_raises_gene_not_found_and_queries_no_source(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    """The resolver answered with no hits: GeneNotFoundError, before any source is queried."""
    mock_mygene("NOTAGENE", None)
    calls = patch_agents("BRCA1")

    with pytest.raises(GeneNotFoundError) as excinfo:
        await Orchestrator().run("NOTAGENE")

    assert excinfo.value.gene == "NOTAGENE"
    assert all(not c for c in calls.values())


async def test_unknown_gene_with_raise_not_found_off_scores_zero_with_warnings(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    """The CLI path (raise_not_found=False): nothing resolves and no source has data -> 0.000."""
    mock_mygene("NOTAGENE", None)
    patch_agents("BRCA1", fail={"open_targets", "pharos", "depmap", "pubmed"})

    bundle = await Orchestrator().run("NOTAGENE", raise_not_found=False)

    assert bundle.aggregate_score == 0.0
    assert bundle.tier() == "LOW"
    assert bundle.n_sources() == 0
    assert any("Open Targets skipped" in e for e in bundle.errors)
    assert any("No evidence sources" in e for e in bundle.errors)
    assert bundle.explanation is not None
    assert bundle.status is PipelineStatus.DONE


@respx.mock
async def test_unreachable_resolver_is_a_warning_not_a_crash(patch_agents: PatchAgents) -> None:
    respx.get(MYGENE_URL).mock(side_effect=httpx.ConnectError("resolver down"))
    calls = patch_agents("BRCA1")

    bundle = await Orchestrator().run("BRCA1")

    assert bundle.status is PipelineStatus.DONE
    assert any("Gene resolution failed" in e for e in bundle.errors)  # carried onto the bundle
    assert calls["open_targets"] == []
    assert bundle.n_sources() == 3


async def test_resolution_status_found_is_recorded_on_the_bundle(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    patch_agents("BRCA1")
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    bundle = await Orchestrator().run("BRCA1")
    assert bundle.metadata is not None and bundle.metadata["resolution"] == "found"


async def test_resolver_answering_no_hits_is_not_found(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("NOSUCHGENE", None)
    patch_agents("BRCA1", fail={"open_targets", "pharos", "depmap", "pubmed"})
    bundle = await Orchestrator().run("NOSUCHGENE", raise_not_found=False)
    assert bundle.metadata is not None and bundle.metadata["resolution"] == "not_found"


@respx.mock
async def test_unreachable_resolver_is_unavailable_not_not_found(patch_agents: PatchAgents) -> None:
    respx.get(MYGENE_URL).mock(side_effect=httpx.ConnectError("down"))
    patch_agents("BRCA1")
    bundle = await Orchestrator().run("BRCA1")
    assert bundle.metadata is not None and bundle.metadata["resolution"] == "unavailable"


@respx.mock
async def test_an_alias_is_not_resolved_to_a_different_gene(patch_agents: PatchAgents) -> None:
    """MyGene resolves HER2 to ERBB2; that must not silently analyse a different symbol."""
    respx.get(MYGENE_URL).mock(
        return_value=httpx.Response(
            200, json={"hits": [{"symbol": "ERBB2", "ensembl": {"gene": "ENSG00000141736"}}]}
        )
    )
    calls = patch_agents("BRCA1")
    with pytest.raises(GeneNotFoundError, match="use ERBB2"):
        await Orchestrator().run("HER2")
    assert all(not c for c in calls.values())
    bundle = await Orchestrator().run("HER2", raise_not_found=False)
    assert bundle.metadata is not None and bundle.metadata["resolution"] == "not_found"
    assert bundle.target_ensembl_id is None
    assert calls["open_targets"] == []  # never queried with ERBB2's ID under the name HER2
    assert any("use ERBB2" in e for e in bundle.errors)


@respx.mock
async def test_resolver_hit_with_matching_symbol_is_found_case_insensitively(
    patch_agents: PatchAgents,
) -> None:
    respx.get(MYGENE_URL).mock(
        return_value=httpx.Response(
            200, json={"hits": [{"symbol": "C10orf120", "ensembl": {"gene": "ENSG00000183559"}}]}
        )
    )
    patch_agents("BRCA1")
    bundle = await Orchestrator().run("c10orf120")
    assert bundle.target_ensembl_id == "ENSG00000183559"


async def test_one_agent_timing_out_still_finishes_with_warning(
    mock_mygene: MockMygene, patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")

    async def times_out(self: PharosAgent, target_symbol: str, **kwargs: Any) -> None:
        raise httpx.ReadTimeout("PHAROS timed out")

    monkeypatch.setattr(PharosAgent, "collect", times_out)

    bundle = await Orchestrator().run("BRCA1")

    assert bundle.status is PipelineStatus.DONE
    assert bundle.druggability_evidence is None
    assert bundle.n_sources() == 3
    assert any("PHAROS error" in e and "timed out" in e for e in bundle.errors)
    assert bundle.aggregate_score is not None
    assert "druggability_evidence" not in bundle.score_breakdown  # missing, not zero
    assert bundle.explanation is not None


@respx.mock
async def test_failed_pubmed_is_no_data_and_other_sources_are_reweighted(
    mock_mygene: MockMygene, patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    PubMed's real collect() runs against a failing API while the other three sources return
    the EGFR fixture. The aggregate must be the re-normalised 3-source score, as if PubMed
    had never been asked, not a score dragged down by a fake 0.0 literature value.
    """
    mock_mygene("EGFR", "ENSG00000146648")
    real_pubmed_collect = PubMedAgent.collect
    patch_agents("EGFR")
    monkeypatch.setattr(PubMedAgent, "collect", real_pubmed_collect)
    respx.get(f"{PUBMED_BASE_URL}/entrez/eutils/esearch.fcgi").mock(return_value=httpx.Response(503))

    bundle = await Orchestrator().run("EGFR")

    fixture = load_fixture("EGFR")
    assert fixture.genetic_evidence and fixture.druggability_evidence and fixture.dependency_evidence
    assert bundle.literature_evidence is None
    assert bundle.n_sources() == 3
    assert "literature_evidence" not in bundle.score_breakdown
    assert bundle.metadata is not None
    weights = bundle.metadata["normalized_weights"]
    assert "literature_evidence" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)

    # EGFR is the "unknown" regime: default weights 0.35 / 0.20 / 0.30, divided by their sum.
    g, d, dep = (
        fixture.genetic_evidence.score,
        fixture.druggability_evidence.score,
        fixture.dependency_evidence.score,
    )
    expected = (0.35 * g + 0.20 * d + 0.30 * dep) / 0.85
    assert bundle.aggregate_score == pytest.approx(expected, abs=1e-4)

    # Had PubMed been counted as a zero, the score would have been visibly lower.
    zero_counted = (0.35 * g + 0.20 * d + 0.30 * dep) / 1.0
    assert bundle.aggregate_score is not None
    assert bundle.aggregate_score > zero_counted


async def test_unexpected_pipeline_error_returns_failed_bundle(
    mock_mygene: MockMygene, patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")

    def boom(self: ScoringAgent, bundle: Any) -> Any:
        raise RuntimeError("scoring blew up")

    monkeypatch.setattr(ScoringAgent, "score", boom)

    bundle = await Orchestrator().run("BRCA1")  # must not raise
    assert bundle.status is PipelineStatus.FAILED
    assert any("scoring blew up" in e for e in bundle.errors)


# --- service layer ---------------------------------------------------------------------


async def test_analyze_gene_passes_disease_to_literature_search(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRAF", "ENSG00000157764")
    calls = patch_agents("KRAS")
    await service.analyze_gene("braf", disease="melanoma")
    assert calls["pubmed"][0]["agent"].disease_term == "melanoma"
    assert calls["pubmed"][0]["symbol"] == "BRAF"


async def test_analyze_gene_keeps_orf_symbols_in_their_real_case(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    """DepMap matches symbols case-sensitively, so 'C10orf120' must not become 'C10ORF120'."""
    mock_mygene("C10orf120", "ENSG00000000001")
    calls = patch_agents("KRAS")
    bundle = await service.analyze_gene("c10orf120")
    assert bundle.target_symbol == "C10orf120"
    assert calls["depmap"][0]["symbol"] == "C10orf120"
    assert calls["pharos"][0]["symbol"] == "C10orf120"


async def test_analyze_gene_defaults_disease_to_cancer(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRAF", "ENSG00000157764")
    calls = patch_agents("KRAS")
    await service.analyze_gene("BRAF", disease="   ")
    assert calls["pubmed"][0]["agent"].disease_term == "cancer"


async def test_compare_genes_returns_ranked_summaries(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("EGFR", "ENSG00000146648")
    mock_mygene("KRAS", "ENSG00000133703")
    patch_agents("BRCA1", fail={"pharos"})

    summaries = await service.compare_genes(["EGFR", "KRAS", "egfr"])  # duplicate dropped

    assert len(summaries) == 2
    assert {s.gene for s in summaries} == {"EGFR", "KRAS"}
    assert all(isinstance(s, GeneSummary) for s in summaries)
    scores = [s.aggregate_score or 0.0 for s in summaries]
    assert scores == sorted(scores, reverse=True)
    for summary in summaries:
        assert summary.druggability_score is None  # failed source is None, not 0
        assert summary.genetic_score is not None
        assert summary.tier == "HIGH"


async def test_compare_genes_requires_genes() -> None:
    with pytest.raises(service.InvalidInputError):
        await service.compare_genes([])


# --- CLI (run.py) ----------------------------------------------------------------------


async def test_cli_no_save_writes_nothing(
    mock_mygene: MockMygene,
    patch_agents: PatchAgents,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")

    code = await run.main(["BRCA1", "--no-llm", "--no-save", "--quiet"])

    out = capsys.readouterr().out
    assert code == 0
    assert "AGGREGATE SCORE" in out
    assert "Saved:" not in out
    assert list(tmp_path.iterdir()) == []  # not even a results/ folder


async def test_cli_out_dir_receives_the_file(
    mock_mygene: MockMygene,
    patch_agents: PatchAgents,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")
    out_dir = tmp_path / "runs"
    fixture_before = (FIXTURE_DIR / "brca1_evidence.json").read_bytes()

    code = await run.main(["BRCA1", "--no-llm", "--out-dir", str(out_dir), "--quiet", "--json-only"])

    assert code == 0
    assert (out_dir / "brca1_evidence.json").exists()
    assert not (tmp_path / "results").exists()
    assert (FIXTURE_DIR / "brca1_evidence.json").read_bytes() == fixture_before
    assert load_fixture("BRCA1").target_symbol == "BRCA1"


async def test_cli_output_path_overrides_out_dir(
    mock_mygene: MockMygene, patch_agents: PatchAgents, tmp_path: Path
) -> None:
    mock_mygene("BRCA1", BRCA1_ENSEMBL)
    patch_agents("BRCA1")
    target = tmp_path / "custom" / "x.json"

    await run.main(["BRCA1", "--output", str(target), "--out-dir", str(tmp_path / "ignored"), "-q"])

    assert target.exists()
    assert not (tmp_path / "ignored").exists()


async def test_cli_rejects_invalid_symbol(capsys: pytest.CaptureFixture[str]) -> None:
    code = await run.main(["BAD;SYMBOL", "--no-save", "--quiet"])
    assert code == 2
    assert "Invalid gene symbol" in capsys.readouterr().err


async def test_cli_multiple_genes_prints_ranking(
    mock_mygene: MockMygene, patch_agents: PatchAgents, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_mygene("EGFR", "ENSG00000146648")
    mock_mygene("KRAS", "ENSG00000133703")
    patch_agents("KRAS")

    code = await run.main(["EGFR", "KRAS", "--no-save", "--quiet"])

    assert code == 0
    assert "RANKING" in capsys.readouterr().out


async def test_cli_shows_the_agent_block_when_an_llm_is_configured(
    mock_mygene: MockMygene,
    patch_agents: PatchAgents,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    mock_mygene("EGFR", "ENSG00000146648")
    patch_agents("EGFR")

    code = await run.main(["EGFR", "--no-save", "--quiet"])

    out = capsys.readouterr().out
    assert code == 0
    assert "AGENT:" in out
    assert "mock / scripted" in out
    assert "open_targets, pharos, depmap, pubmed" in out
    assert "Explanation:  llm" in out


async def test_cli_no_llm_flag_beats_the_environment(
    mock_mygene: MockMygene,
    patch_agents: PatchAgents,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    mock_mygene("EGFR", "ENSG00000146648")
    patch_agents("EGFR")

    code = await run.main(["EGFR", "--no-llm", "--no-save", "--quiet"])

    out = capsys.readouterr().out
    assert code == 0 and "AGGREGATE SCORE" in out
    assert "AGENT:" not in out


async def test_cli_with_no_llm_configured_falls_back_and_finishes(
    mock_mygene: MockMygene,
    patch_agents: PatchAgents,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_mygene("EGFR", "ENSG00000146648")
    patch_agents("EGFR")  # LLM_PROVIDER is unset

    code = await run.main(["EGFR", "--no-save", "--quiet"])

    out = capsys.readouterr().out
    assert code == 0 and "AGGREGATE SCORE" in out
    assert "none available (deterministic fallback)" in out
    assert "fallback:     plan: no LLM available" in out



@respx.mock
async def test_resolver_asks_for_scope_symbol_and_picks_the_exact_hit(
    patch_agents: PatchAgents,
) -> None:
    """scope=symbol still lists near matches; the exact symbol wins even when it is not first."""
    route = respx.get(MYGENE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "hits": [
                    {"symbol": "EGILA", "ensembl": {"gene": "ENSG00000258451"}},
                    {"symbol": "EGFR", "ensembl": {"gene": "ENSG00000146648"}},
                ]
            },
        )
    )
    patch_agents("EGFR")
    bundle = await Orchestrator().run("EGFR")
    assert route.calls.last.request.url.params["scope"] == "symbol"
    assert bundle.target_ensembl_id == "ENSG00000146648"
    assert bundle.metadata is not None and bundle.metadata["resolution"] == "found"


@respx.mock
async def test_near_matches_without_an_exact_symbol_are_not_found(
    patch_agents: PatchAgents,
) -> None:
    respx.get(MYGENE_URL).mock(
        return_value=httpx.Response(
            200, json={"hits": [{"symbol": "EGILA", "ensembl": {"gene": "ENSG00000258451"}}]}
        )
    )
    patch_agents("EGFR")
    with pytest.raises(GeneNotFoundError):
        await Orchestrator().run("EGF")
