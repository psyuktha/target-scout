"""The four evidence sources: canonical names and how they map onto bundle slots."""

from __future__ import annotations

from typing import Literal

SourceName = Literal["open_targets", "pharos", "depmap", "pubmed"]

SOURCE_NAMES: tuple[SourceName, ...] = ("open_targets", "pharos", "depmap", "pubmed")

LABELS: dict[SourceName, str] = {
    "open_targets": "Open Targets",
    "pharos": "PHAROS",
    "depmap": "DepMap",
    "pubmed": "PubMed",
}

SLOTS: dict[SourceName, str] = {
    "open_targets": "genetic_evidence",
    "pharos": "druggability_evidence",
    "depmap": "dependency_evidence",
    "pubmed": "literature_evidence",
}

SOURCE_FOR_SLOT: dict[str, SourceName] = {slot: name for name, slot in SLOTS.items()}

DESCRIPTIONS: dict[SourceName, str] = {
    "open_targets": "genetic disease associations (needs a resolved Ensembl ID)",
    "pharos": "druggability: target development level, known drugs and ligands",
    "depmap": "CRISPR dependency across cancer cell lines (cancer-focused)",
    "pubmed": "publication volume and topics for the gene and disease term",
}
