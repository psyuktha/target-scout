"""
Shared service layer: the single place that runs the pipeline.

The CLI (run.py), and later the FastAPI app, the MCP server and the eval harness, all call
these functions rather than building the graph themselves.

With `use_llm` on, the LLM configured by the LLM_PROVIDER / LLM_MODEL / GOOGLE_API_KEY
environment variables plans which sources to query and reviews the evidence. If none is
configured, or its calls fail, the deterministic pipeline runs instead; it never raises.
"""

from __future__ import annotations

import asyncio

from .fixtures import NoFixtureError
from .llm import get_llm
from .orchestrator import Emit, Orchestrator
from .schemas import EvidenceBundle, GeneSummary
from .symbols import GeneNotFoundError, InvalidInputError, normalize_gene

DEFAULT_MAX_CONCURRENT = 3
MIN_COMPARE_GENES = 2
MAX_COMPARE_GENES = 6

__all__ = [
    "GeneNotFoundError",
    "MAX_COMPARE_GENES",
    "MIN_COMPARE_GENES",
    "InvalidInputError",
    "NoFixtureError",
    "analyze_gene",
    "analyze_many",
    "compare_genes",
    "normalize_gene",
]


async def analyze_gene(
    gene: str,
    disease: str | None = None,
    use_llm: bool = True,
    emit: Emit | None = None,
    raise_not_found: bool = True,
) -> EvidenceBundle:
    """
    Run the pipeline for one gene and return its EvidenceBundle.

    DATA_MODE=fixtures serves recorded evidence (and raises NoFixtureError for other genes).

    Args:
        gene:    gene symbol, e.g. "BRCA1" (case-insensitive).
        disease: optional disease term used for the literature search (default "cancer").
        use_llm: let the LLM plan sources and review evidence (falls back when unavailable).
        emit:    optional progress callback, emit(event_name, data).
        raise_not_found: raise GeneNotFoundError when the resolver finds no such gene (the CLI
                 passes False to keep its warn-and-score-0.000 behaviour).

    Raises:
        InvalidInputError: the symbol is empty or malformed.
        NoFixtureError:    DATA_MODE=fixtures and the gene has no recorded fixture.
        GeneNotFoundError: the resolver was reachable and found no gene with this exact symbol.
                           An unreachable resolver is only a warning on the bundle.

    Source failures never raise; they are reported in `bundle.errors`.
    """
    symbol = normalize_gene(gene)
    orchestrator = Orchestrator(disease_term=disease.strip()) if disease and disease.strip() \
        else Orchestrator()
    llm = get_llm() if use_llm else None
    return await orchestrator.run(
        symbol, emit=emit, use_llm=use_llm, llm=llm, raise_not_found=raise_not_found
    )


async def analyze_many(
    genes: list[str],
    disease: str | None = None,
    use_llm: bool = False,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    raise_not_found: bool = True,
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
            return await analyze_gene(
                symbol, disease=disease, use_llm=use_llm, raise_not_found=raise_not_found
            )

    bundles = await asyncio.gather(*(one(s) for s in symbols))
    return sorted(bundles, key=lambda b: b.aggregate_score or 0.0, reverse=True)


async def compare_genes(
    genes: list[str],
    use_llm: bool = False,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
) -> list[GeneSummary]:
    """
    Analyze several genes and return one summary row each, ranked best first.

    Raises InvalidInputError unless there are 2-6 distinct genes (after de-duplication).
    """
    distinct = list(dict.fromkeys(normalize_gene(g) for g in genes)) if genes else []
    if not MIN_COMPARE_GENES <= len(distinct) <= MAX_COMPARE_GENES:
        raise InvalidInputError(
            f"Compare needs {MIN_COMPARE_GENES}-{MAX_COMPARE_GENES} distinct genes, "
            f"got {len(distinct)}"
        )
    bundles = await analyze_many(distinct, use_llm=use_llm, max_concurrent=max_concurrent)
    return [GeneSummary.from_bundle(b) for b in bundles]
