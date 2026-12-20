"""
Code scorers for the TargetScout evals (no LLM, no network).

Each scorer is a plain `check_*` function over one case's `outputs` (what `evals.run_evals`
produces for the gene) and `expectations` (the golden case), wrapped as an MLflow `@scorer`.
The plain functions are what the unit tests call.

outputs:       gene, error_code, tier, score, sources_queried, sources_with_data,
               explanation_texts, bundle (EvidenceBundle as JSON), latency_ms
expectations:  expected_tier, expected_min, expected_max, required_sources, expected_error
"""

from __future__ import annotations

from typing import Any

from mlflow.genai.scorers import scorer

from agent4target.grounding import ungrounded_numbers
from agent4target.schemas import EvidenceBundle


def check_tier_match(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    """Predicted tier equals the golden tier. Error cases match on the error code instead."""
    expected_error = expectations.get("expected_error")
    if expected_error:
        return outputs.get("error_code") == expected_error
    return outputs.get("error_code") is None and outputs.get("tier") == expectations["expected_tier"]


def check_score_in_range(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    """Aggregate score inside [expected_min, expected_max]. Error cases must produce no score."""
    score = outputs.get("score")
    if expectations.get("expected_error"):
        return score is None
    if score is None:
        return False
    return bool(expectations["expected_min"] <= score <= expectations["expected_max"])


def check_sources_sufficient(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    """
    Every required source was both queried (the planner did not leave it out) and returned data.
    Required sources are the ones with non-empty data in the gene's recorded fixture.
    """
    required = set(expectations.get("required_sources") or [])
    queried = set(outputs.get("sources_queried") or [])
    with_data = set(outputs.get("sources_with_data") or [])
    return required <= queried and required <= with_data


def ungrounded(outputs: dict[str, Any]) -> list[str]:
    """Numbers in the explanation text that are not in the evidence bundle (empty = grounded)."""
    bundle = outputs.get("bundle")
    texts = outputs.get("explanation_texts") or []
    if not bundle or not texts:
        return []
    return ungrounded_numbers(texts, EvidenceBundle.model_validate(bundle))


def check_no_hallucinated_numbers(outputs: dict[str, Any]) -> bool:
    """
    Every number in the explanation appears in the evidence bundle (commas and percent signs
    normalised, matched to the displayed precision; the scoring weights and tier cut-offs are
    allowlisted). Nothing to check, as for an error case, passes.
    """
    return not ungrounded(outputs)


@scorer
def tier_match(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    return check_tier_match(outputs, expectations)


@scorer
def score_in_range(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    return check_score_in_range(outputs, expectations)


@scorer
def sources_sufficient(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    return check_sources_sufficient(outputs, expectations)


@scorer
def no_hallucinated_numbers(outputs: dict[str, Any]) -> bool:
    return check_no_hallucinated_numbers(outputs)


SCORERS = [tier_match, score_in_range, sources_sufficient, no_hallucinated_numbers]
