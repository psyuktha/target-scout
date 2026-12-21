"""MCP server: tools are listed, return schema-valid output, and report bad input as errors."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import jsonschema
import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from agent4target.mcp_server import mcp
from agent4target.schemas import ComparisonResult, TargetReport

MockMygene = Callable[[str, str | None], None]
PatchAgents = Callable[..., dict[str, list[Any]]]


def structured(result: Any) -> dict[str, Any]:
    assert not result.is_error, result
    assert result.structured_content is not None
    content: dict[str, Any] = result.structured_content
    return content


async def test_lists_both_tools_with_schemas() -> None:
    async with Client(mcp) as client:
        listed = await client.list_tools()
    tools = {t.name: t for t in listed.tools}
    assert set(tools) == {"score_target", "compare_targets"}
    for tool in tools.values():
        assert tool.description
        assert tool.input_schema["type"] == "object"
        assert tool.output_schema is not None
    assert tools["score_target"].input_schema["required"] == ["gene"]
    assert tools["compare_targets"].input_schema["required"] == ["genes"]


async def test_score_target_output_matches_schema(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRCA1", "ENSG00000012048")
    patch_agents("BRCA1")

    async with Client(mcp) as client:
        listed = await client.list_tools()
        schemas = {t.name: t.output_schema for t in listed.tools}
        result = await client.call_tool("score_target", {"gene": "brca1"})

    data = structured(result)
    jsonschema.validate(data, schemas["score_target"])  # explicit schema check
    report = TargetReport.model_validate(data)  # and the pydantic model
    assert report.summary.gene == "BRCA1"
    assert report.summary.tier == "HIGH"
    assert report.target_type == "tumor_suppressor"
    assert report.summary.genetic_score is not None
    assert report.assessment
    assert report.summary.errors == []


async def test_score_target_reports_failed_source_as_null_not_zero(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("EGFR", "ENSG00000146648")
    patch_agents("EGFR", fail={"pharos"})

    async with Client(mcp) as client:
        result = await client.call_tool("score_target", {"gene": "EGFR"})

    data = structured(result)
    assert data["summary"]["druggability_score"] is None
    assert data["summary"]["genetic_score"] is not None


async def test_score_target_passes_disease_through(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("BRAF", "ENSG00000157764")
    calls = patch_agents("KRAS")
    async with Client(mcp) as client:
        await client.call_tool("score_target", {"gene": "BRAF", "disease": "melanoma"})
    assert calls["pubmed"][0]["agent"].disease_term == "melanoma"


async def test_compare_targets_output_matches_schema_and_is_ranked(
    mock_mygene: MockMygene, patch_agents: PatchAgents
) -> None:
    mock_mygene("EGFR", "ENSG00000146648")
    mock_mygene("KRAS", "ENSG00000133703")
    patch_agents("KRAS")

    async with Client(mcp) as client:
        listed = await client.list_tools()
        schemas = {t.name: t.output_schema for t in listed.tools}
        result = await client.call_tool("compare_targets", {"genes": ["EGFR", "KRAS"]})

    data = structured(result)
    jsonschema.validate(data, schemas["compare_targets"])
    comparison = ComparisonResult.model_validate(data)
    assert {r.gene for r in comparison.results} == {"EGFR", "KRAS"}
    scores = [r.aggregate_score or 0.0 for r in comparison.results]
    assert scores == sorted(scores, reverse=True)
    assert all(r.tier == "HIGH" for r in comparison.results)


@pytest.mark.parametrize("bad", ["", 'BRCA1"', 'X"}) { evil', "BRCA1 KRAS", "A" * 31])
async def test_score_target_invalid_symbol_is_a_tool_error(bad: str) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("score_target", {"gene": bad})
    assert result.is_error
    assert "Invalid gene symbol" in result.content[0].text  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "genes",
    [[], ["EGFR"], ["EGFR", "egfr"], ["A1", "B2", "C3", "D4", "E5", "F6", "G7"], ["EGFR", 'KRAS"']],
)
async def test_compare_targets_rejects_bad_gene_lists(genes: list[str]) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("compare_targets", {"genes": genes})
    assert result.is_error


async def test_server_starts_over_stdio_and_lists_tools() -> None:
    """The real entry point (python -m agent4target.mcp_server) boots and answers over stdio."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "agent4target.mcp_server"])
    async with Client(params) as client:
        listed = await client.list_tools()
    assert {t.name for t in listed.tools} == {"score_target", "compare_targets"}
