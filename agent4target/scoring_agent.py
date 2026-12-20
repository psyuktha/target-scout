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

from .schemas import HIGH_THRESHOLD, MEDIUM_THRESHOLD, EvidenceBundle, PipelineStatus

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


# Weight regimes applied once a target has been classified.
ONCOGENE_WEIGHTS: dict[str, float] = {
    "genetic_evidence":      0.35,
    "dependency_evidence":   0.35,
    "druggability_evidence": 0.20,
    "literature_evidence":   0.10,
}

TUMOR_SUPPRESSOR_WEIGHTS: dict[str, float] = {
    "genetic_evidence":      0.50,
    "literature_evidence":   0.30,
    "pathway_actionability": 0.20,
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

    def __init__(self, weights: dict[str, float] | None = None):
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

    def classify_target(self, bundle: EvidenceBundle) -> str:
        genetic = bundle.genetic_evidence.score if bundle.genetic_evidence else 0
        dependency = bundle.dependency_evidence.score if bundle.dependency_evidence else 0
        druggability = bundle.druggability_evidence.score if bundle.druggability_evidence else 0

        # 🔴 Tumor suppressor pattern (strong genetics + low druggability)
        if genetic > 0.9 and druggability < 0.8:
            return "tumor_suppressor"

        # 🟢 Oncogene pattern (dependency-driven)
        if dependency > 0.3:
            return "oncogene"

        return "unknown"

    def score(self, bundle: EvidenceBundle) -> EvidenceBundle:
        """
        Compute aggregate_score and score_breakdown for a bundle.

        Modifies the bundle in-place and returns it.
        Sets bundle.status = SCORING while running.

        Args:
            bundle: EvidenceBundle with at least one evidence slot filled.

        Returns:
            The same bundle with aggregate_score, score_breakdown, and scoring_result set.
        """
        bundle.status = PipelineStatus.SCORING

        target_type = self.classify_target(bundle)

        if target_type == "oncogene":
            custom_weights = ONCOGENE_WEIGHTS.copy()
        elif target_type == "tumor_suppressor":
            custom_weights = TUMOR_SUPPRESSOR_WEIGHTS.copy()
        else:
            custom_weights = self.weights.copy()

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

        # Add pathway_actionability if present
        if bundle.pathway_actionability is not None:
            available["pathway_actionability"] = bundle.pathway_actionability

        # For tumor suppressors, invert dependency score
        if target_type == "tumor_suppressor" and "dependency_evidence" in available:
            available["dependency_evidence"] = 1 - available["dependency_evidence"]

        if not available:
            logger.warning(
                f"[Scoring] {bundle.target_symbol}: No evidence available — "
                f"cannot compute score. Setting score = 0.0"
            )
            bundle.aggregate_score = 0.0
            bundle.score_breakdown  = {}
            warning = "No evidence sources returned data — score is 0.0"
            if warning not in bundle.errors:  # scoring re-runs after a retry round
                bundle.errors.append(warning)
            bundle.status = PipelineStatus.DONE
            bundle.scoring_result = {
                "target_type": target_type,
                "direct_target": False,
                "indirect_target": False,
                "confidence": "low",
                "biological_score": 0.0,
                "actionability_score": 0.0
            }
            return bundle

        # ── Step 2: Re-normalize weights to available sources only ───────────
        raw_weights = {
            slot: custom_weights.get(slot, 0.0)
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
        bundle.score_breakdown = {
            slot: round(score, 4)
            for slot, score in available.items()
        }

        bundle.metadata = getattr(bundle, "metadata", {})
        bundle.metadata["normalized_weights"] = {
            slot: round(w, 4)
            for slot, w in normalized_weights.items()
        }

        bundle.aggregate_score = round(aggregate, 4)

        # Compute confidence
        def get_confidence(score: float) -> str:
            if score >= HIGH_THRESHOLD:
                return "high"
            elif score >= MEDIUM_THRESHOLD:
                return "medium"
            else:
                return "low"

        confidence = get_confidence(aggregate)

        # Compute actionability_score
        actionability_score = 0.0
        if bundle.druggability_evidence:
            if target_type == "tumor_suppressor":
                actionability_score = 1 - bundle.druggability_evidence.score
            else:
                actionability_score = bundle.druggability_evidence.score

        # Compute direct and indirect
        direct_target = False
        indirect_target = False
        if target_type == "oncogene":
            direct_target = (
                bundle.dependency_evidence is not None
                and bundle.dependency_evidence.score > 0.25
            )
        elif target_type == "tumor_suppressor":
            indirect_target = True

        result = {
            "target_type": target_type,
            "direct_target": direct_target,
            "indirect_target": indirect_target,
            "confidence": confidence,
            "biological_score": bundle.aggregate_score,
            "actionability_score": round(actionability_score, 4)
        }

        bundle.scoring_result = result

        score_summary = ", ".join(
            f"{slot.split('_')[0]}={value:.3f}" for slot, value in available.items()
        )
        logger.info(
            f"[Scoring] {bundle.target_symbol}: "
            f"biological_score={result['biological_score']:.3f} "
            f"type={target_type} "
            f"from {len(available)} sources "
            f"({score_summary})"
        )

        bundle.status = PipelineStatus.DONE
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
