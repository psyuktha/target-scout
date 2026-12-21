"""Pydantic models reject out-of-range scores and unknown enum values."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agent4target.schemas import (
    DependencyEvidence,
    DevelopmentLevel,
    DruggabilityEvidence,
    EvidenceBundle,
    GeneResolutionResult,
    GeneSummary,
    GeneticEvidence,
    LiteratureEvidence,
)
from tests.conftest import FIXTURE_GENES, load_fixture


@pytest.mark.parametrize("bad", [-0.01, 1.01, 5.0])
def test_evidence_score_out_of_range_rejected(bad: float) -> None:
    with pytest.raises(ValidationError):
        LiteratureEvidence(score=bad, n_publications=10)
    with pytest.raises(ValidationError):
        GeneticEvidence(score=bad, top_disease_id="X", top_disease_name="x", top_disease_score=0.5)


@pytest.mark.parametrize("ok", [0.0, 0.5, 1.0])
def test_evidence_score_boundaries_accepted(ok: float) -> None:
    assert LiteratureEvidence(score=ok, n_publications=1).score == ok


def test_unknown_development_level_rejected() -> None:
    with pytest.raises(ValidationError):
        DruggabilityEvidence(score=0.5, development_level="Tmystery")  # type: ignore[arg-type]


def test_known_development_levels_accepted() -> None:
    for level in ("Tclin", "Tchem", "Tbio", "Tdark"):
        evidence = DruggabilityEvidence(score=0.5, development_level=level)  # type: ignore[arg-type]
        assert evidence.development_level is DevelopmentLevel(level)


@pytest.mark.parametrize("field", ["dependency_fraction", "selectivity_fraction"])
def test_dependency_fractions_bounded(field: str) -> None:
    base: dict[str, Any] = {
        "score": 0.1,
        "n_dependent_lines": 1,
        "n_total_lines": 10,
        "dependency_fraction": 0.1,
    }
    base[field] = 1.5
    with pytest.raises(ValidationError):
        DependencyEvidence(**base)


@pytest.mark.parametrize("field", ["aggregate_score", "pathway_actionability"])
def test_bundle_scores_bounded(field: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceBundle(target_symbol="T", **{field: 1.2})


def test_bundle_helpers() -> None:
    bundle = EvidenceBundle(target_symbol="T", literature_evidence=LiteratureEvidence(score=0.5, n_publications=3))
    assert bundle.n_sources() == 1
    assert not bundle.is_complete()
    assert set(bundle.missing_sources()) == {
        "genetic_evidence",
        "druggability_evidence",
        "dependency_evidence",
    }


def test_resolution_flag_follows_ensembl_id() -> None:
    assert GeneResolutionResult(symbol="X").resolution_succeeded is False
    assert GeneResolutionResult(symbol="X", ensembl_id="ENSG1").resolution_succeeded is True


@pytest.mark.parametrize("gene", FIXTURE_GENES)
def test_recorded_fixtures_validate_and_round_trip(gene: str) -> None:
    bundle = load_fixture(gene)
    assert bundle.target_symbol == gene
    assert bundle.is_complete()
    again = EvidenceBundle.model_validate_json(bundle.model_dump_json())
    assert again == bundle


def test_gene_summary_keeps_missing_sources_as_none_not_zero() -> None:
    bundle = EvidenceBundle(
        target_symbol="T",
        aggregate_score=0.7,
        literature_evidence=LiteratureEvidence(score=0.4, n_publications=3),
        errors=["PHAROS error: boom"],
    )
    summary = GeneSummary.from_bundle(bundle)
    assert summary.tier == "HIGH"
    assert summary.literature_score == 0.4
    assert summary.genetic_score is None
    assert summary.druggability_score is None
    assert summary.dependency_score is None
    assert summary.errors == ["PHAROS error: boom"]


def test_gene_summary_rejects_bad_tier() -> None:
    with pytest.raises(ValidationError):
        GeneSummary(gene="T", tier="EXTREME")  # type: ignore[arg-type]


# ── Timestamps: aware UTC in memory, "Z" in JSON ──────────────────────────────


def test_naive_timestamps_are_read_as_utc_and_written_with_a_z() -> None:
    from datetime import UTC, datetime

    from agent4target.schemas import EvidenceBundle

    bundle = EvidenceBundle(target_symbol="EGFR", created_at=datetime(2026, 3, 25, 10, 0, 0))
    assert bundle.created_at.tzinfo is UTC
    assert bundle.model_dump(mode="json")["created_at"] == "2026-03-25T10:00:00Z"


def test_offsets_are_converted_to_utc() -> None:
    from datetime import datetime, timedelta, timezone

    from agent4target.schemas import EvidenceBundle

    ist = timezone(timedelta(hours=5, minutes=30))
    bundle = EvidenceBundle(target_symbol="EGFR", completed_at=datetime(2026, 1, 1, 5, 30, tzinfo=ist))
    assert bundle.model_dump(mode="json")["completed_at"] == "2026-01-01T00:00:00Z"


def test_default_timestamps_are_aware_and_duration_works() -> None:
    from datetime import UTC, datetime

    from agent4target.schemas import EvidenceBundle

    bundle = EvidenceBundle(target_symbol="EGFR")
    assert bundle.created_at.tzinfo is not None
    bundle.completed_at = datetime.now(UTC)
    duration = bundle.duration_seconds()  # aware minus naive used to raise TypeError
    assert duration is not None and duration >= 0


def test_old_recordings_with_naive_stamps_load_as_utc() -> None:
    from tests.conftest import load_fixture

    stamp = load_fixture("BRCA1").genetic_evidence
    assert stamp is not None and stamp.retrieved_at.utcoffset().total_seconds() == 0  # type: ignore[union-attr]
    assert stamp.model_dump(mode="json")["retrieved_at"].endswith("Z")
