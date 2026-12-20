"""The grounding check allows the published weights, tier cut-offs and derived counts only."""

from __future__ import annotations

from agent4target.grounding import evidence_numbers, ungrounded_numbers
from agent4target.scoring_agent import DEFAULT_WEIGHTS, ONCOGENE_WEIGHTS, TUMOR_SUPPRESSOR_WEIGHTS
from tests.conftest import load_fixture


def test_scoring_weights_and_cutoffs_are_allowed() -> None:
    bundle = load_fixture("EGFR")
    allowed = evidence_numbers(bundle)
    for weights in (DEFAULT_WEIGHTS, ONCOGENE_WEIGHTS, TUMOR_SUPPRESSOR_WEIGHTS):
        assert set(weights.values()) <= allowed
    assert {0.65, 0.35} <= allowed
    assert ungrounded_numbers(["Genetic evidence is weighted 35% and literature 10%."], bundle) == []


def test_the_remaining_disease_count_is_allowed() -> None:
    bundle = load_fixture("EGFR")
    assert bundle.genetic_evidence is not None
    remaining = bundle.genetic_evidence.n_diseases - 3
    assert ungrounded_numbers([f"Top three listed, and {remaining} more."], bundle) == []


def test_an_arbitrary_number_is_still_flagged() -> None:
    bundle = load_fixture("EGFR")
    assert ungrounded_numbers(["Supported by 91,234 trials."], bundle) == ["91,234"]
    assert ungrounded_numbers(["Score is 0.9999."], bundle) == ["0.9999"]
