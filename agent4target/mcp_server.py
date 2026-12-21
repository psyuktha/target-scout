"""
MCP server exposing TargetScout to MCP clients (Claude Desktop, Claude Code, ...).

Tools:
    score_target(gene, disease=None)   -> TargetReport
    compare_targets(genes)             -> ComparisonResult

Both go through agent4target.service, the same code path as the CLI. Run over stdio with:

    python -m agent4target.mcp_server

Anything written to stdout would corrupt the stdio protocol, so all logging goes to stderr.
"""

from __future__ import annotations

import logging
import sys

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import service
from .env import load_env
from .schemas import ComparisonResult, TargetReport

mcp = MCPServer("target-scout")


@mcp.tool()
async def score_target(gene: str, disease: str | None = None) -> TargetReport:
    """
    Score one gene as a therapeutic target, with a plain-English explanation.

    Queries Open Targets, PHAROS, DepMap and PubMed, combines them into an aggregate score in
    [0, 1] and a HIGH / MEDIUM / LOW tier. A source with no data is reported as null (never 0)
    and noted in `summary.errors`; the remaining sources are re-weighted.

    Args:
        gene:    HGNC gene symbol, e.g. "EGFR".
        disease: optional disease term for the literature search (default "cancer").
    """
    try:
        bundle = await service.analyze_gene(gene, disease=disease, use_llm=False)
    except (service.InvalidInputError, service.NoFixtureError, service.GeneNotFoundError) as e:
        raise ToolError(str(e)) from e
    return TargetReport.from_bundle(bundle)


@mcp.tool()
async def compare_targets(genes: list[str]) -> ComparisonResult:
    """
    Compare 2-6 genes side by side, ranked best first.

    Each row has the tier, the aggregate score and the four per-source scores (null = no data).

    Args:
        genes: 2 to 6 distinct HGNC gene symbols, e.g. ["EGFR", "KRAS", "TP53"].
    """
    try:
        summaries = await service.compare_genes(genes, use_llm=False)
    except (service.InvalidInputError, service.NoFixtureError, service.GeneNotFoundError) as e:
        raise ToolError(str(e)) from e
    return ComparisonResult(results=summaries)


def main() -> None:
    load_env()
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    mcp.run()


if __name__ == "__main__":
    main()
