"""
DATA_MODE=fixtures: serve recorded evidence instead of calling the live APIs.

Only genes with a recorded fixture (tests/fixtures/<gene>_evidence.json, indexed by manifest.json)
work in this mode. Any other gene raises NoFixtureError; nothing is ever invented.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from .schemas import EvidenceBundle

DataMode = Literal["live", "fixtures"]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


class NoFixtureError(LookupError):
    """DATA_MODE=fixtures and there is no recorded fixture for this gene."""

    def __init__(self, gene: str) -> None:
        super().__init__(f"No fixture for gene {gene!r}; fixtures mode only serves recorded genes")
        self.gene = gene


def data_mode(value: str | None = None) -> DataMode:
    """The data mode: the argument, else $DATA_MODE, else live. Unknown values mean live."""
    raw = (value if value is not None else os.environ.get("DATA_MODE", "")).strip().lower()
    return "fixtures" if raw == "fixtures" else "live"


def fixture_dir() -> Path:
    override = os.environ.get("FIXTURE_DIR", "").strip()
    return Path(override) if override else DEFAULT_FIXTURE_DIR


def fixture_path(gene: str) -> Path:
    return fixture_dir() / f"{gene.lower()}_evidence.json"


def has_fixture(gene: str) -> bool:
    return fixture_path(gene).is_file()


def load_fixture(gene: str) -> EvidenceBundle:
    """The recorded bundle for `gene`, read fresh from disk. Raises NoFixtureError."""
    path = fixture_path(gene)
    if not path.is_file():
        raise NoFixtureError(gene)
    return EvidenceBundle.model_validate_json(path.read_text())


def available_genes() -> list[str]:
    """Genes that have a fixture, by the symbol stored in each file."""
    genes: list[str] = []
    for path in sorted(fixture_dir().glob("*_evidence.json")):
        genes.append(EvidenceBundle.model_validate_json(path.read_text()).target_symbol)
    return genes
