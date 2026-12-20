"""
Shared service layer: the single place that runs the pipeline.

The CLI (run.py), and later the FastAPI app, the MCP server and the eval harness, all call
these functions rather than building the graph themselves.

`use_llm` is accepted now so the signature is stable, but has no effect until the LLM
planner/reflect nodes are added: the pipeline is still fully deterministic.
"""

from __future__ import annotations

import asyncio
import re

from .orchestrator import Emit, Orchestrator
from .schemas import EvidenceBundle, GeneSummary

# HGNC-style symbols plus a little slack (e.g. "HLA-A", "C1orf112", "MT-ND1"). The symbol is
# interpolated into a GraphQL query string by the PHAROS agent, so anything else is rejected.
_GENE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,29}$")

DEFAULT_MAX_CONCURRENT = 3


class InvalidInputError(ValueError):
    """The caller supplied a gene symbol (or gene list) that cannot be analysed."""


def normalize_gene(gene: str) -> str:
    """Strip, upper-case and validate a gene symbol."""
    symbol = gene.strip().upper()
    if not _GENE_PATTERN.match(symbol):
        raise InvalidInputError(f"Invalid gene symbol: {gene!r}")
    return symbol


async def analyze_gene(
    gene: str,
    disease: str | None = None,
    use_llm: bool = True,
    emit: Emit | None = None,
) -> EvidenceBundle:
    """
    Run the pipeline for one gene and return its EvidenceBundle.

    Args:
        gene:    gene symbol, e.g. "BRCA1" (case-insensitive).
        disease: optional disease term used for the literature search (default "cancer").
        use_llm: reserved for the LLM agent; currently has no effect.
        emit:    optional progress callback, emit(event_name, data).

    Raises:
        InvalidInputError: the symbol is empty or malformed.

    Source failures never raise; they are reported in `bundle.errors`.
    """
    symbol = normalize_gene(gene)
    del use_llm  # reserved, see module docstring
    orchestrator = Orchestrator(disease_term=disease.strip()) if disease and disease.strip() \
        else Orchestrator()
    return await orchestrator.run(symbol, emit=emit)


async def analyze_many(
    genes: list[str],
    disease: str | None = None,
    use_llm: bool = False,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
) -> list[EvidenceBundle]:
    """
    Analyze several genes concurrently. Duplicates are dropped (first occurrence wins).

    Returns bundles ranked best first (by aggregate score).
    """
    if not genes:
        raise InvalidInputError("At least one gene is required")
    symbols = list(dict.fromkeys(normalize_gene(g) for g in genes))

    semaphore = asyncio.Semaphore(max(1, max_concurrent))

    async def one(symbol: str) -> EvidenceBundle:
        async with semaphore:
            return await analyze_gene(symbol, disease=disease, use_llm=use_llm)

    bundles = await asyncio.gather(*(one(s) for s in symbols))
    return sorted(bundles, key=lambda b: b.aggregate_score or 0.0, reverse=True)


async def compare_genes(
    genes: list[str],
    use_llm: bool = False,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
) -> list[GeneSummary]:
    """Analyze several genes and return one summary row each, ranked best first."""
    bundles = await analyze_many(genes, use_llm=use_llm, max_concurrent=max_concurrent)
    return [GeneSummary.from_bundle(b) for b in bundles]
