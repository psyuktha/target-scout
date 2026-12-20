"""Gene-symbol validation: real HGNC symbols pass, anything that could break a query is rejected."""

from __future__ import annotations

import pytest

from agent4target import service
from agent4target.symbols import GENE_PATTERN, InvalidInputError, normalize_gene

# Real symbols. The first three are the ones called out in review; the orf/readthrough ones
# were taken from the DepMap gene list (all 19,395 of its symbols pass GENE_PATTERN).
REAL_SYMBOLS = [
    "HLA-A",
    "MT-CO1",
    "C1orf112",
    "BRCA1",
    "TP53",
    "KRAS",
    "EGFR",
    "HLA-DRB1",
    "MT-ND1",
    "NKX2-1",
    "IGHV1-69",
    "CDKN2A",
    "H2AC6",
    "C10orf120",
    "CXorf40A",
    "C19orf48P",
    "C8orf44-SGK3",
    "RP11-34P13.7",
]


@pytest.mark.parametrize("symbol", REAL_SYMBOLS)
def test_real_symbols_are_accepted(symbol: str) -> None:
    assert GENE_PATTERN.fullmatch(symbol)
    assert normalize_gene(symbol)  # does not raise


@pytest.mark.parametrize(
    ("typed", "canonical"),
    [
        ("brca1", "BRCA1"),
        ("  Brca1 ", "BRCA1"),
        ("hla-a", "HLA-A"),
        ("mt-co1", "MT-CO1"),
        # open-reading-frame symbols keep their lower-case "orf"
        ("C1orf112", "C1orf112"),
        ("c1orf112", "C1orf112"),
        ("C1ORF112", "C1orf112"),
        ("c10orf120", "C10orf120"),
        ("cxorf40a", "CXorf40A"),
        ("C19ORF48P", "C19orf48P"),
        ("c8orf44-sgk3", "C8orf44-SGK3"),
        ("RP11-34P13.7", "RP11-34P13.7"),
    ],
)
def test_canonical_casing(typed: str, canonical: str) -> None:
    assert normalize_gene(typed) == canonical


@pytest.mark.parametrize("symbol", REAL_SYMBOLS)
def test_canonical_form_is_stable(symbol: str) -> None:
    once = normalize_gene(symbol)
    assert normalize_gene(once) == once


HOSTILE = [
    "",
    "   ",
    'BRCA1"',  # quote
    '"BRCA1',
    'X"}) { evil',  # GraphQL breakout
    "BRCA1'",
    "BRCA1\\",
    "BRCA1{",
    "BRCA1}",
    "BRCA1(",
    "BRCA1)",
    "BRCA1; DROP",
    "BRCA1 KRAS",  # space
    "BRCA1\nKRAS",  # newline inside
    "BRCA1\tKRAS",
    "BRCA1\x00",
    "BRCA1$",
    "BRCA1#",
    "BRCA1@",
    "BRCA1\u00e9",  # non-ASCII
    "\u0411RCA1",
    "-BRCA1",  # must start alphanumeric
    ".BRCA1",
    "_BRCA1",
    "A" * 31,  # too long
]


@pytest.mark.parametrize("bad", HOSTILE)
def test_hostile_or_malformed_symbols_are_rejected(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        normalize_gene(bad)


def test_length_limit_boundary() -> None:
    assert normalize_gene("A" * 30) == "A" * 30
    with pytest.raises(InvalidInputError):
        normalize_gene("A" * 31)


def test_surrounding_whitespace_is_stripped_not_rejected() -> None:
    assert normalize_gene("\n BRCA1 \n") == "BRCA1"


@pytest.mark.parametrize("bad", HOSTILE)
async def test_service_rejects_before_any_request(bad: str) -> None:
    # No respx mock is active and sockets are blocked: reaching the network would error out
    # differently. The service must raise InvalidInputError first.
    with pytest.raises(service.InvalidInputError):
        await service.analyze_gene(bad)


def test_service_reexports_the_same_error_class() -> None:
    assert service.InvalidInputError is InvalidInputError
    assert service.normalize_gene is normalize_gene
