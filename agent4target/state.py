"""The LangGraph state shared by every node."""

from __future__ import annotations

from typing import Any, TypedDict

from .schemas import EvidenceBundle, GeneResolutionResult


class PipelineState(TypedDict, total=False):
    # Input
    gene_symbol:   str
    disease_id:    str
    disease_term:  str
    use_llm:       bool
    data_mode:     str   # live | fixtures
    raise_not_found: bool  # stop after resolve when the gene definitively does not exist

    # Set by resolve node
    resolution:    GeneResolutionResult
    resolution_status: str   # found | not_found | unavailable

    # Set by plan node: sources to query in the first round, and why
    plan:          list[str]
    plan_reason:   str

    # Set by collect node: evidence so far, and how many collection rounds have run
    bundle:        EvidenceBundle
    round:         int

    # Set by reflect node: {action: accept|retry, reason, sources, fallback, capped}
    reflection:    dict[str, Any]

    # Warnings raised before the bundle exists, and every place the LLM was bypassed
    errors:        list[str]
    fallbacks:     list[str]
