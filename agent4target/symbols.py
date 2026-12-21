"""Gene-symbol validation and canonical casing, shared by the CLI, service and orchestrator."""

from __future__ import annotations

import re

# Accepts HGNC-style symbols, including HLA-A, MT-CO1, C1orf112, C8orf44-SGK3 and clone-based
# names such as RP11-34P13.7. It rejects quotes, braces, backslashes, spaces, control characters
# and non-ASCII. The PHAROS agent pastes the symbol into a GraphQL string, so this is what
# keeps a hostile symbol from breaking out of the query.
GENE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,29}")

# HGNC keeps a lower-case "orf" in open-reading-frame symbols (C10orf120, CXorf40, C19orf48P).
# DepMap matches symbols case-sensitively, so upper-casing these would silently find nothing.
_ORF = re.compile(r"^(C(?:\d+|X|Y))ORF(\d+)")


class InvalidInputError(ValueError):
    """The caller supplied a gene symbol (or gene list) that cannot be analysed."""


class GeneNotFoundError(LookupError):
    """The gene resolver was reachable and definitively found no gene with this exact symbol."""

    def __init__(self, gene: str, message: str | None = None) -> None:
        super().__init__(message or f"Gene {gene!r} was not found: not an official gene symbol")
        self.gene = gene


def normalize_gene(gene: str) -> str:
    """Strip, validate and put a gene symbol in canonical case (upper, except `orf`)."""
    symbol = gene.strip()
    if not GENE_PATTERN.fullmatch(symbol):
        raise InvalidInputError(f"Invalid gene symbol: {gene!r}")
    return _ORF.sub(r"\1orf\2", symbol.upper())
