"""DATA_MODE=fixtures: recorded genes are served with no network; anything else is an error."""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.client import Client

import run
from agent4target import fixtures, service
from agent4target.fixtures import NoFixtureError
from agent4target.mcp_server import mcp
from agent4target.orchestrator import Orchestrator
from agent4target.scoring_agent import ScoringAgent
from tests.conftest import FIXTURE_GENES, load_fixture


def test_data_mode_defaults_to_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_MODE", raising=False)
    assert fixtures.data_mode() == "live"
    assert fixtures.data_mode("nonsense") == "live"


def test_data_mode_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_MODE", " Fixtures ")
    assert fixtures.data_mode() == "fixtures"
    assert fixtures.data_mode("live") == "live"  # an explicit argument wins


def test_available_genes_lists_every_recorded_fixture() -> None:
    genes = set(fixtures.available_genes())
    assert set(FIXTURE_GENES) <= genes
    assert len(genes) >= 12


def test_no_fixture_error_names_the_gene() -> None:
    with pytest.raises(NoFixtureError, match="NOSUCHGENE"):
        fixtures.load_fixture("NOSUCHGENE")


def test_fixture_dir_can_be_overridden(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FIXTURE_DIR", str(tmp_path))
    assert fixtures.available_genes() == []
    assert not fixtures.has_fixture("EGFR")


@pytest.mark.parametrize("gene", ["EGFR", "KRAS", "SACK1A"])
async def test_fixtures_mode_serves_the_recorded_evidence(
    gene: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mocks and sockets are blocked: the evidence can only have come from the fixture."""
    monkeypatch.setenv("DATA_MODE", "fixtures")
    bundle = await service.analyze_gene(gene, use_llm=False)

    recorded = load_fixture(gene)
    assert bundle.genetic_evidence == recorded.genetic_evidence
    assert bundle.dependency_evidence == recorded.dependency_evidence
    assert bundle.target_ensembl_id == recorded.target_ensembl_id
    expected = ScoringAgent().score(
        recorded.model_copy(update={"aggregate_score": None, "explanation": None})
    )
    assert bundle.aggregate_score == expected.aggregate_score
    assert bundle.metadata["resolution"] == "found"


async def test_fixtures_mode_unknown_gene_raises_no_fixture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")
    with pytest.raises(NoFixtureError):
        await service.analyze_gene("ABCD1", use_llm=False)


async def test_explicit_data_mode_argument_beats_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_MODE", "live")
    bundle = await Orchestrator().run("EGFR", data_mode="fixtures")
    assert bundle.genetic_evidence is not None


async def test_fixtures_mode_works_with_the_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    bundle = await service.analyze_gene("TP53", use_llm=True)
    assert bundle.metadata["agent"]["explanation_source"] in {"llm", "deterministic"}
    assert bundle.metadata["agent"]["plan"]


async def test_cli_reports_no_fixture_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")
    code = await run.main(["ABCD1", "--no-llm", "--no-save", "--quiet"])
    assert code == 2
    assert "no fixture for gene" in capsys.readouterr().err.lower()


async def test_mcp_tool_reports_no_fixture_as_a_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")
    async with Client(mcp) as client:
        result = await client.call_tool("score_target", {"gene": "ABCD1"})
    assert result.is_error
