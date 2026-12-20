"""ScoringAgent: weights per target type, missing-source re-weighting, tier cut-offs."""

from __future__ import annotations

from typing import Any

import pytest

from agent4target.explanation_agent import ExplanationAgent
from agent4target.schemas import (
    ConfidenceLevel,
    DependencyEvidence,
    DevelopmentLevel,
    DruggabilityEvidence,
    EvidenceBundle,
    GeneticEvidence,
    LiteratureEvidence,
    PipelineStatus,
)
from agent4target.scoring_agent import DEFAULT_WEIGHTS, ScoringAgent
from tests.conftest import load_fixture


def make_bundle(
    genetic: float | None = None,
    drug: float | None = None,
    dep: float | None = None,
    lit: float | None = None,
) -> EvidenceBundle:
    """A bundle whose evidence slots carry exactly the given scores (None = source missing)."""
    bundle = EvidenceBundle(target_symbol="TEST")
    if genetic is not None:
        bundle.genetic_evidence = GeneticEvidence(
            score=genetic, top_disease_id="X", top_disease_name="x", top_disease_score=genetic
        )
    if drug is not None:
        bundle.druggability_evidence = DruggabilityEvidence(
            score=drug, development_level=DevelopmentLevel.TCHEM
        )
    if dep is not None:
        bundle.dependency_evidence = DependencyEvidence(
            score=dep, n_dependent_lines=1, n_total_lines=10, dependency_fraction=0.1
        )
    if lit is not None:
        bundle.literature_evidence = LiteratureEvidence(score=lit, n_publications=100)
    return bundle


def weights_of(bundle: EvidenceBundle) -> dict[str, float]:
    assert bundle.metadata is not None
    weights: dict[str, float] = bundle.metadata["normalized_weights"]
    return weights


# --- classification --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"genetic": 0.95, "drug": 0.5, "dep": 0.1}, "tumor_suppressor"),
        ({"genetic": 0.95, "drug": 0.9, "dep": 0.5}, "oncogene"),  # druggable: not a suppressor
        ({"genetic": 0.5, "drug": 0.5, "dep": 0.6}, "oncogene"),
        ({"genetic": 0.5, "drug": 0.5, "dep": 0.3}, "unknown"),  # dependency must exceed 0.3
        ({"genetic": 0.9, "drug": 0.5, "dep": 0.1}, "unknown"),  # genetics must exceed 0.9
        ({"lit": 0.8}, "unknown"),
    ],
)
def test_classify_target(kwargs: dict[str, float], expected: str) -> None:
    assert ScoringAgent().classify_target(make_bundle(**kwargs)) == expected


# --- weighted score --------------------------------------------------------------------


def test_default_weights_sum_to_one() -> None:
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_unknown_type_uses_default_weights() -> None:
    bundle = ScoringAgent().score(make_bundle(genetic=0.5, drug=0.5, dep=0.2, lit=0.5))
    # 0.35*0.5 + 0.20*0.5 + 0.30*0.2 + 0.15*0.5
    assert bundle.aggregate_score == pytest.approx(0.41, abs=1e-4)
    assert bundle.scoring_result is not None
    assert bundle.scoring_result["target_type"] == "unknown"
    assert weights_of(bundle) == pytest.approx(DEFAULT_WEIGHTS)


def test_oncogene_weights() -> None:
    bundle = ScoringAgent().score(make_bundle(genetic=0.5, drug=0.5, dep=0.6, lit=0.5))
    # genetic .35, dependency .35, druggability .20, literature .10
    assert bundle.aggregate_score == pytest.approx(0.35 * 0.5 + 0.35 * 0.6 + 0.2 * 0.5 + 0.1 * 0.5, abs=1e-4)
    assert bundle.scoring_result is not None
    assert bundle.scoring_result["target_type"] == "oncogene"
    assert bundle.scoring_result["direct_target"] is True
    assert bundle.scoring_result["indirect_target"] is False


def test_tumor_suppressor_ignores_druggability_and_dependency() -> None:
    bundle = ScoringAgent().score(make_bundle(genetic=0.95, drug=0.5, dep=0.4, lit=0.8))
    # Only genetic (0.50) and literature (0.30) carry weight -> renormalised to 0.625 / 0.375.
    assert bundle.aggregate_score == pytest.approx(0.625 * 0.95 + 0.375 * 0.8, abs=1e-4)
    weights = weights_of(bundle)
    assert weights["genetic_evidence"] == pytest.approx(0.625)
    assert weights["literature_evidence"] == pytest.approx(0.375)
    assert weights["druggability_evidence"] == 0.0
    assert weights["dependency_evidence"] == 0.0
    assert bundle.scoring_result is not None
    assert bundle.scoring_result["indirect_target"] is True
    # Actionability for a suppressor is the inverse of druggability.
    assert bundle.scoring_result["actionability_score"] == pytest.approx(0.5)


def test_custom_weights_are_normalised() -> None:
    agent = ScoringAgent(weights={"genetic_evidence": 3.0, "literature_evidence": 1.0})
    bundle = agent.score(make_bundle(genetic=0.8, lit=0.4))
    assert bundle.aggregate_score == pytest.approx(0.75 * 0.8 + 0.25 * 0.4)


def test_unknown_weight_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown weight keys"):
        ScoringAgent(weights={"nonsense": 1.0})


# --- missing sources -------------------------------------------------------------------


def test_missing_sources_are_renormalised_not_penalised() -> None:
    full = ScoringAgent().score(make_bundle(genetic=0.5, drug=0.5, dep=0.2, lit=0.5))
    partial = ScoringAgent().score(make_bundle(genetic=0.5, lit=0.5))
    # Two sources, both 0.5 -> 0.5 regardless of the weights that were dropped.
    assert partial.aggregate_score == pytest.approx(0.5)
    assert sum(weights_of(partial).values()) == pytest.approx(1.0)
    assert set(partial.score_breakdown) == {"genetic_evidence", "literature_evidence"}
    assert full.aggregate_score != partial.aggregate_score


def test_single_source_equals_its_score() -> None:
    bundle = ScoringAgent().score(make_bundle(lit=0.42))
    assert bundle.aggregate_score == pytest.approx(0.42)


def test_no_sources_gives_zero_with_warning() -> None:
    bundle = ScoringAgent().score(make_bundle())
    assert bundle.aggregate_score == 0.0
    assert bundle.score_breakdown == {}
    assert any("No evidence sources" in e for e in bundle.errors)
    assert bundle.status is PipelineStatus.DONE
    assert bundle.scoring_result is not None
    assert bundle.scoring_result["confidence"] == "low"


# --- tier cut-offs (>= 0.65 HIGH, >= 0.35 MEDIUM, else LOW) ----------------------------

TIER_CASES = [
    (0.65, "HIGH"),
    (0.6499, "MEDIUM"),
    (0.35, "MEDIUM"),
    (0.3499, "LOW"),
    (0.0, "LOW"),
    (1.0, "HIGH"),
]


@pytest.mark.parametrize(("score", "tier"), TIER_CASES)
def test_bundle_tier_cutoffs(score: float, tier: str) -> None:
    bundle = EvidenceBundle(target_symbol="T", aggregate_score=score)
    assert bundle.tier() == tier
    assert bundle.confidence_tier() is ConfidenceLevel[tier]


@pytest.mark.parametrize(("score", "tier"), TIER_CASES)
def test_explanation_agent_uses_same_cutoffs(score: float, tier: str) -> None:
    assert ExplanationAgent()._confidence_tier(score) is ConfidenceLevel[tier]


@pytest.mark.parametrize(("score", "tier"), [(0.65, "high"), (0.6499, "medium"), (0.35, "medium"), (0.3499, "low")])
def test_scoring_result_confidence_cutoffs(score: float, tier: str) -> None:
    # A lone literature score is passed through unchanged, so it lands exactly on the cut-off.
    bundle = ScoringAgent().score(make_bundle(lit=score))
    assert bundle.scoring_result is not None
    assert bundle.scoring_result["confidence"] == tier


def test_unscored_bundle_has_no_tier() -> None:
    bundle = EvidenceBundle(target_symbol="T")
    assert bundle.tier() is None
    assert bundle.confidence_tier() is None


# --- recorded fixtures, re-scored with current code ------------------------------------


@pytest.mark.parametrize(
    ("gene", "target_type"),
    [
        ("BRCA1", "tumor_suppressor"),
        ("TP53", "tumor_suppressor"),
        ("KRAS", "oncogene"),
        ("EGFR", "unknown"),
    ],
)
def test_recorded_evidence_rescored(gene: str, target_type: str) -> None:
    """Scores are recomputed from the evidence slots; stored scores in fixtures may be stale."""
    fixture = load_fixture(gene)
    bundle = EvidenceBundle(
        target_symbol=gene,
        genetic_evidence=fixture.genetic_evidence,
        druggability_evidence=fixture.druggability_evidence,
        dependency_evidence=fixture.dependency_evidence,
        literature_evidence=fixture.literature_evidence,
    )
    scored = ScoringAgent().score(bundle)
    assert scored.scoring_result is not None
    assert scored.scoring_result["target_type"] == target_type
    assert scored.aggregate_score is not None
    assert 0.0 <= scored.aggregate_score <= 1.0
    assert scored.tier() == "HIGH"  # all four are well-studied cancer genes


def test_scoring_does_not_mutate_inputs_between_runs() -> None:
    """Scoring twice is idempotent."""
    args: dict[str, Any] = {"genetic": 0.5, "drug": 0.5, "dep": 0.6, "lit": 0.5}
    first = ScoringAgent().score(make_bundle(**args)).aggregate_score
    second = ScoringAgent().score(make_bundle(**args)).aggregate_score
    assert first == second
