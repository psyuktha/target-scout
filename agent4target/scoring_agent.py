# agent4target/scoring_agent.py
#
# ScoringAgent — computes aggregate_score from all available evidence
#
# Takes a fully or partially populated EvidenceBundle and:
#   1. Collects scores from whichever evidence sources are present
#   2. Applies default weights (genetic=0.35, depmap=0.30, pharos=0.20, lit=0.15)
#   3. Re-normalizes weights if any source is missing (so they still sum to 1.0)
#   4. Computes weighted average → aggregate_score
#   5. Populates score_breakdown showing each source's contribution
#
# Design decision: missing sources don't crash or bias the score.
# A gene with 3 sources is scored fairly against one with 4 sources
# because weights always sum to 1.0 regardless.

from __future__ import annotations

import logging
from typing import Optional

from .schemas import EvidenceBundle, PipelineStatus

logger = logging.getLogger(__name__)

# ── Default weights ────────────────────────────────────────────────────────────
#
# Why these values?
#
# genetic (0.35) = HIGHEST
#   Genetic association = the strongest biological signal.
#   If a gene is causally linked to disease at the genome level,
#   that's the most direct evidence it matters.
#
# depmap (0.30) = SECOND HIGHEST
#   Functional dependency = direct experimental evidence.
#   CRISPR screens show whether cancer cells actually need this gene.
#   Complements genetic evidence with causality.
#
# pharos (0.20) = MEDIUM
#   Druggability is important but derivative.
#   A Tclin gene (drug exists) is clearly valuable, but the drug's
#   existence tells us about tractability, not about disease relevance.
#
# literature (0.15) = LOWEST
#   Publication count correlates with importance but also with how
#   long the gene has been known. Famous old genes score high here
#   even if they're poor targets. Lowest weight accordingly.

DEFAULT_WEIGHTS: dict[str, float] = {
    "genetic_evidence":      0.35,
    "druggability_evidence": 0.20,
    "dependency_evidence":   0.30,
    "literature_evidence":   0.15,
}


class ScoringAgent:
    """
    Computes aggregate_score for a populated EvidenceBundle.

    Usage:
        agent = ScoringAgent()
        bundle = agent.score(bundle)
        print(bundle.aggregate_score)   # e.g. 0.671

    Custom weights example (emphasize druggability):
        agent = ScoringAgent(weights={
            "genetic_evidence":      0.25,
            "druggability_evidence": 0.40,
            "dependency_evidence":   0.25,
            "literature_evidence":   0.10,
        })
    """

    def __init__(self, weights: Optional[dict[str, float]] = None):
        """
        Args:
            weights: Optional custom weight dict. Keys must match evidence
                     slot names in EvidenceBundle. Values need not sum to 1 —
                     they are normalized automatically.
        """
        self.weights = weights or DEFAULT_WEIGHTS.copy()

        # Validate weight keys
        valid_keys = set(DEFAULT_WEIGHTS.keys())
        bad_keys = set(self.weights.keys()) - valid_keys
        if bad_keys:
            raise ValueError(
                f"Unknown weight keys: {bad_keys}. "
                f"Valid keys: {valid_keys}"
            )

    def score(self, bundle: EvidenceBundle) -> EvidenceBundle:
        """
        Compute aggregate_score and score_breakdown for a bundle.

        Modifies the bundle in-place and returns it.
        Sets bundle.status = SCORING while running.

        Args:
            bundle: EvidenceBundle with at least one evidence slot filled.

        Returns:
            The same bundle with aggregate_score and score_breakdown set.
        """
        bundle.status = PipelineStatus.SCORING

        # ── Step 1: Find which sources have data ──────────────────────────────
        # Map: evidence slot name → score value (only non-None slots)
        available: dict[str, float] = {}

        slot_map = {
            "genetic_evidence":      bundle.genetic_evidence,
            "druggability_evidence": bundle.druggability_evidence,
            "dependency_evidence":   bundle.dependency_evidence,
            "literature_evidence":   bundle.literature_evidence,
        }

        for slot_name, evidence in slot_map.items():
            if evidence is not None:
                available[slot_name] = evidence.score

        if not available:
            logger.warning(
                f"[Scoring] {bundle.target_symbol}: No evidence available — "
                f"cannot compute score. Setting aggregate_score = 0.0"
            )
            bundle.aggregate_score = 0.0
            bundle.score_breakdown  = {}
            bundle.errors.append("No evidence sources returned data — score is 0.0")
            bundle.status = PipelineStatus.DONE
            return bundle

        # ── Step 2: Re-normalize weights to available sources only ───────────
        # Example: if PHAROS is missing, its 0.20 weight is redistributed
        # proportionally among the other three sources.
        #
        # Why re-normalize instead of just ignoring?
        # If we skip re-normalization, weights sum to 0.80 (not 1.0),
        # which would make all scores artificially lower for genes that
        # happen to be absent from one database. That's unfair.

        raw_weights = {
            slot: self.weights.get(slot, 0.0)
            for slot in available
        }
        total_weight = sum(raw_weights.values())

        if total_weight == 0:
            # Shouldn't happen, but guard against divide-by-zero
            normalized_weights = {slot: 1.0 / len(available) for slot in available}
        else:
            normalized_weights = {
                slot: w / total_weight
                for slot, w in raw_weights.items()
            }

        # ── Step 3: Weighted average ──────────────────────────────────────────
        aggregate = sum(
            normalized_weights[slot] * score
            for slot, score in available.items()
        )

        # Clamp to [0, 1] to absorb any floating point imprecision
        aggregate = max(0.0, min(1.0, aggregate))

        # ── Step 4: Record breakdown ──────────────────────────────────────────
        # score_breakdown stores each source's raw score (not weighted)
        # so researchers can see exactly what each database contributed
        bundle.score_breakdown = {
            slot: round(score, 4)
            for slot, score in available.items()
        }

        # Also store what weights were actually used (after re-normalization)
        bundle.metadata = getattr(bundle, "metadata", {})
        bundle.score_breakdown={
            slot: round(w, 4)
            for slot, w in normalized_weights.items()
        }

        bundle.aggregate_score = round(aggregate, 4)

        logger.info(
            f"[Scoring] {bundle.target_symbol}: "
            f"aggregate={bundle.aggregate_score:.3f} "
            f"from {len(available)}/4 sources "
            f"({', '.join(f'{s.split('_')[0]}={v:.3f}'for s, v in available.items())})" )

        return bundle

    def explain_weights(self) -> str:
        """
        Return a human-readable explanation of the weight configuration.
        Useful for ExplanationAgent and CLI output.
        """
        lines = ["Score weights (before re-normalization):"]
        for slot, weight in sorted(self.weights.items(), key=lambda x: -x[1]):
            source_name = slot.replace("_evidence", "").replace("_", " ").title()
            lines.append(f"  {source_name}: {weight:.0%}")
        return "\n".join(lines)
