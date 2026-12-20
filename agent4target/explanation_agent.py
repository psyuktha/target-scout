from __future__ import annotations

import logging

from .schemas import (
    HIGH_THRESHOLD,
    MEDIUM_THRESHOLD,
    ConfidenceLevel,
    DevelopmentLevel,
    DiseaseAssociation,
    EvidenceBundle,
    PipelineStatus,
    StructuredExplanation,
)
from .sources import SOURCE_FOR_SLOT, SOURCE_NAMES

logger = logging.getLogger(__name__)

# ── Confidence thresholds ─────────────────────────────────────────────────────
# Based on the score distribution observed across diverse genes:
#   Tclin + strong genetics + strong depmap → ~0.85–0.95
#   Tclin + moderate genetics + weak depmap → ~0.55–0.70
#   Tbio  + moderate genetics               → ~0.35–0.55
#   Unknown gene with few papers            → ~0.10–0.30



class ExplanationAgent:
    """
    Generates a StructuredExplanation from a scored EvidenceBundle.

    All output is deterministic — given the same bundle, always produces
    the same explanation. No randomness, no LLM calls.

    Usage:
        agent = ExplanationAgent()
        bundle = agent.explain(bundle)
        print(bundle.explanation.overall_assessment)
    """

    def explain(self, bundle: EvidenceBundle) -> EvidenceBundle:
        """
        Generate explanation for a scored bundle.

        Requires bundle.aggregate_score to be set (ScoringAgent must run first).
        Modifies bundle.explanation in-place and returns the bundle.

        Args:
            bundle: Scored EvidenceBundle (aggregate_score must not be None)

        Returns:
            Bundle with explanation field populated.
        """
        if bundle.aggregate_score is None:
            logger.warning(
                f"[Explanation] {bundle.target_symbol}: "
                f"aggregate_score is None — run ScoringAgent first"
            )
            return bundle

        bundle.status = PipelineStatus.EXPLAINING

        score      = bundle.aggregate_score
        confidence = self._confidence_tier(score)
        overall       = self._build_overall_assessment(bundle, score, confidence)
        rationale     = self._build_score_rationale(bundle)
        supporting    = self._build_supporting_evidence(bundle)
        caveats       = self._build_caveats(bundle)
        diseases_summ = self._build_diseases_summary(bundle)

        bundle.explanation = StructuredExplanation(
            target_symbol=bundle.target_symbol,
            overall_assessment=overall,
            confidence_level=confidence,
            score_rationale=rationale,
            supporting_evidence=supporting,
            caveats=caveats,
            diseases_summary=diseases_summ,
        )

        bundle.status = PipelineStatus.DONE

        logger.info(
            f"[Explanation] {bundle.target_symbol}: "
            f"confidence={confidence.value}, "
            f"{len(supporting)} supporting facts, "
            f"{len(caveats)} caveats"
        )

        return bundle

    def _confidence_tier(self, score: float) -> ConfidenceLevel:
        if score >= HIGH_THRESHOLD:
            return ConfidenceLevel.HIGH
        if score >= MEDIUM_THRESHOLD:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW

    @staticmethod
    def _slot_to_label(slot: str) -> str:
        """Map internal slot names to human-readable labels."""
        labels = {
            "genetic_evidence": "Open Targets",
            "druggability_evidence": "PHAROS",
            "dependency_evidence": "DepMap",
            "literature_evidence": "PubMed",
        }
        return labels.get(slot, slot)

    def _build_overall_assessment(
        self,
        bundle: EvidenceBundle,
        score: float,
        confidence: ConfidenceLevel,
    ) -> str:
        """
        One-sentence verdict that summarizes everything.
        Format: "[gene] is a [confidence] confidence therapeutic target
                 (aggregate score: [X])[, with brief reason]."
        """
        gene = bundle.target_symbol

        # Confidence descriptor
        tier_desc = {
            ConfidenceLevel.HIGH:   "high",
            ConfidenceLevel.MEDIUM: "medium",
            ConfidenceLevel.LOW:    "low",
        }[confidence]

        # Find the strongest and weakest evidence sources
        weights = (bundle.metadata or {}).get("normalized_weights", {})

        contributions = {
            k: bundle.score_breakdown.get(k, 0) * weights.get(k, 0)
            for k in weights
        }

        if contributions:
            strongest = max(contributions, key=lambda k: contributions[k])
            weakest   = min(contributions, key=lambda k: contributions[k])

            strongest_label = self._slot_to_label(strongest)
            weakest_label   = self._slot_to_label(weakest)

            suffix = (
                f", supported primarily by {strongest_label} evidence"
                f" (contribution: {contributions[strongest]:.2f})"
            )

            # Only mention weak signal if it's notably different
            if contributions[strongest] - contributions[weakest] > 0.3:
                if weakest_label == "PHAROS":
                    suffix += ", with limited clinical druggability (no approved drugs)"
                elif weakest_label == "DepMap":
                    suffix += ", with limited functional dependency evidence"
                elif weakest_label == "PubMed":
                    suffix += ", with limited literature support"
                else:
                    suffix += f", with limited {weakest_label} evidence"
        else:
            suffix = ""

        n_sources = bundle.n_sources()
        completeness = "" if n_sources == 4 else f" [{n_sources}/4 sources available]"

        # Check if tumor suppressor
        is_tumor_suppressor = (
            bundle.scoring_result and
            bundle.scoring_result.get("target_type") == "tumor_suppressor"
        )

        actionability = (
            bundle.scoring_result.get("actionability_score")
            if bundle.scoring_result else None
        )

        if is_tumor_suppressor:
            assessment = (
                f"{gene} is a {tier_desc}-confidence cancer-associated tumor suppressor "
                f"(biological score: {score:.3f}), not directly druggable"
                f"{' and highly relevant for indirect targeting strategies such as synthetic lethality' if actionability and actionability < 0.5 else ''}"
                f"{completeness}{suffix}."
            )
        else:
            assessment = (
                f"{gene} is a {tier_desc}-confidence therapeutic target "
                f"(aggregate score: {score:.3f}){completeness}{suffix}."
            )

        if bundle.scoring_result:
            actionability = bundle.scoring_result.get("actionability_score")
            if actionability is not None and actionability < 0.4:
                assessment += " Overall therapeutic actionability is limited despite strong biological relevance."

        return assessment

    def _build_score_rationale(self, bundle: EvidenceBundle) -> dict[str, str]:
        """
        Maps each source name → one-sentence plain English reason for its score.
        Every sentence is derived directly from a field in the evidence object.
        """
        rationale: dict[str, str] = {}

        ge = bundle.genetic_evidence
        if ge is not None:
            top_assoc = max(ge.all_associations, key=lambda x: x.score)
            top_disease = top_assoc.disease_name
            top_score   = top_assoc.score
            n_diseases  = ge.n_diseases

            if n_diseases > 1:
                rationale["open_targets"] = (
                    f"Associated with {n_diseases} diseases in Open Targets. "
                    f"Strongest: {top_disease} (score {top_score:.3f}). "
                    f"Score={ge.score:.3f} (includes breadth bonus for "
                    f"multi-disease relevance)."
                )
            else:
                rationale["open_targets"] = (
                    f"Associated with {top_disease} in Open Targets "
                    f"(score {top_score:.3f}). Score={ge.score:.3f}."
                )
        else:
            rationale["open_targets"] = "No data returned from Open Targets."

        de = bundle.druggability_evidence
        if de is not None:
            level = de.development_level.value
            level_meaning = {
                DevelopmentLevel.TCLIN.value: "approved drugs exist for this target",
                DevelopmentLevel.TCHEM.value: "active chemical compounds are known",
                DevelopmentLevel.TBIO.value:  "biologically characterized, no drugs yet",
                DevelopmentLevel.TDARK.value: "almost nothing known about this target",
            }.get(level, level)

            drug_str = (
                f"{de.n_drugs} drugs, {de.n_ligands} ligands"
                if de.n_drugs > 0
                else f"{de.n_ligands} ligands (no approved drugs yet)"
            )

            rationale["pharos"] = (
                f"PHAROS development level {level} — {level_meaning}. "
                f"{drug_str}. Linked to {de.n_diseases} diseases. "
                f"Score={de.score:.3f}."
            )
        else:
            rationale["pharos"] = "No data returned from PHAROS."

        dep = bundle.dependency_evidence
        if dep is not None:
            dep_pct = dep.dependency_fraction * 100
            sel_pct = dep.selectivity_fraction * 100

            base_sentence = (
                f"Dependent in {dep.n_dependent_lines}/{dep.n_total_lines} "
                f"cancer cell lines ({dep_pct:.1f}%)"
            )

            if dep.n_strongly_selective > 0:
                base_sentence += (
                    f", of which {dep.n_strongly_selective} ({sel_pct:.1f}%) "
                    f"are strongly selective (cancer-type-specific)"
                )

            if dep.is_common_essential:
                base_sentence += (
                    ". CAUTION: Common essential — required by most cell types "
                    "including healthy cells. Score penalized by -0.25."
                )

            is_tumor_suppressor = (
                bundle.scoring_result and
                bundle.scoring_result.get("target_type") == "tumor_suppressor"
            )

            if is_tumor_suppressor:
                rationale["depmap"] = (
                    f"{base_sentence}. Low dependency is expected for tumor suppressors, "
                    f"which are typically inactivated in cancer. Raw score={dep.score:.3f}."
                )
            else:
                rationale["depmap"] = f"{base_sentence}. Score={dep.score:.3f}."

        else:
            rationale["depmap"] = "No data returned from DepMap."

        lit = bundle.literature_evidence
        if lit is not None:
            n = lit.n_publications

            if n == 0:
                study_desc = "No publications found"
            elif n < 10:
                study_desc = f"{n} publications — very poorly studied"
            elif n < 100:
                study_desc = f"{n} publications — modestly studied"
            elif n < 1_000:
                study_desc = f"{n} publications — well studied"
            elif n < 10_000:
                study_desc = f"{n:,} publications — extensively studied"
            else:
                study_desc = f"{n:,} publications — landmark gene in the field"

            if lit.cancer_types_mentioned:
                cancer_str = ", ".join(lit.cancer_types_mentioned[:3])
                study_desc += f". Literature predominantly covers: {cancer_str}"

            rationale["pubmed"] = f"{study_desc}. Score={lit.score:.3f}."
        else:
            rationale["pubmed"] = "No data returned from PubMed."

        return rationale

    def _build_supporting_evidence(self, bundle: EvidenceBundle) -> list[str]:
        """
        Key facts from the data as a flat, numbered list.
        Each item is one concrete, verifiable fact with a number.
        """
        facts: list[str] = []

        ge = bundle.genetic_evidence
        if ge is not None:
            prioritized_disease = self._prioritize_disease(ge.all_associations)
            facts.append(
                f"Genetic association: {prioritized_disease.disease_name} "
                f"(Open Targets score: {prioritized_disease.score:.3f})"
            )
            if ge.n_diseases > 1:
                # List top 3 diseases
                top_3 = ge.all_associations[:3]
                disease_list = ", ".join(
                    f"{a.disease_name} ({a.score:.2f})"
                    for a in top_3
                )
                facts.append(
                    f"Disease breadth: associated with {ge.n_diseases} diseases "
                    f"— {disease_list}"
                )

        de = bundle.druggability_evidence
        if de is not None:
            facts.append(
                f"Druggability: PHAROS level {de.development_level.value} "
                f"— {de.n_drugs} drugs, {de.n_ligands} ligands"
            )
            if de.protein_name:
                facts.append(f"Protein: {de.protein_name}")

        dep = bundle.dependency_evidence
        if dep is not None:
            facts.append(
                f"Cancer dependency: essential in "
                f"{dep.n_dependent_lines}/{dep.n_total_lines} cell lines "
                f"({dep.dependency_fraction:.1%})"
            )
            if dep.n_strongly_selective > 0:
                facts.append(
                    f"Selective essentiality: {dep.n_strongly_selective} lines "
                    f"show cancer-type-specific dependence"
                )

        lit = bundle.literature_evidence
        if lit is not None:
            facts.append(
                f"Literature: {lit.n_publications:,} PubMed publications "
                f"(query: {lit.query_used or 'N/A'})"
            )
            if lit.top_concepts:
                concepts_str = ", ".join(lit.top_concepts[:4])
                facts.append(f"Key concepts in literature: {concepts_str}")

        return facts


    def _build_caveats(self, bundle: EvidenceBundle) -> list[str]:
        """
        Red flags and warnings. Each caveat is a specific concern
        derived from data — not a general disclaimer.
        """
        caveats: list[str] = []

        dep = bundle.dependency_evidence
        if dep is not None and dep.is_common_essential:
            caveats.append(
                "COMMON ESSENTIAL: This gene is required by most cell lines, "
                "including healthy cells. A drug targeting it would likely cause "
                "broad toxicity, not just cancer-specific effects. "
                "Consider combination strategies or selective delivery."
            )

        lit = bundle.literature_evidence
        if (
            dep is not None
            and dep.dependency_fraction < 0.15
            and lit is not None
            and lit.n_publications > 1000
        ):
            caveats.append(
                f"Tumor suppressor biology: {bundle.target_symbol} is frequently inactivated in cancer, resulting in low dependency scores. This limits direct drug targeting but enables indirect strategies such as synthetic lethality."
            )

        queried = set((bundle.metadata or {}).get("sources_queried", SOURCE_NAMES))

        if bundle.druggability_evidence is None and "pharos" in queried:
            caveats.append(
                "PHAROS data unavailable — druggability could not be assessed. "
                "Manually check PHAROS (pharos.nih.gov) for this target."
            )
        elif (
            bundle.druggability_evidence is not None
            and bundle.druggability_evidence.development_level == DevelopmentLevel.TDARK
        ):
            caveats.append(
                f"Tdark target: {bundle.target_symbol} is poorly characterized "
                f"in PHAROS — no approved drugs, few known ligands. "
                f"Significant research investment would be required before "
                f"this target can be drugged."
            )

        not_queried = [
            slot for slot in bundle.missing_sources() if SOURCE_FOR_SLOT[slot] not in queried
        ]
        if not_queried:
            caveats.append(
                f"Not queried: {', '.join(self._slot_to_label(s) for s in not_queried)} "
                f"(skipped by the planner as unlikely to add information)."
            )

        missing = [s for s in bundle.missing_sources() if s not in not_queried]
        if missing:
            missing_labels = [self._slot_to_label(s) for s in missing]
            caveats.append(
                f"Incomplete analysis: data unavailable from "
                f"{', '.join(missing_labels)}. Score may be under- or "
                f"over-estimated relative to targets with complete data."
            )

        if bundle.aggregate_score is not None and bundle.aggregate_score < MEDIUM_THRESHOLD:
            caveats.append(
                f"Low overall evidence score ({bundle.aggregate_score:.3f}). "
                f"This target is not strongly supported by current data. "
                f"Re-evaluate if new experimental data becomes available."
            )

        for error in bundle.errors:
            caveats.append(f"Pipeline warning: {error}")

        return caveats

    def _build_diseases_summary(self, bundle: EvidenceBundle) -> str | None:
        """
        Brief summary of disease associations from Open Targets.
        Only generated if multiple disease associations are present.
        Returns None if no genetic evidence or only one disease.
        """
        ge = bundle.genetic_evidence
        if ge is None or ge.n_diseases <= 1:
            return None

        # Top 3 associations
        top = ge.all_associations[:3]
        disease_list = ", ".join(
            f"{a.disease_name} ({a.score:.2f})"
            for a in top
        )

        suffix = ""
        if ge.n_diseases > 3:
            suffix = f", and {ge.n_diseases - 3} more"

        return (
            f"Associated with {ge.n_diseases} diseases in Open Targets: "
            f"{disease_list}{suffix}."
        )

    @staticmethod
    def _prioritize_disease(diseases: list[DiseaseAssociation]) -> DiseaseAssociation:
        # Prefer cancer over rare syndromes
        for d in diseases:
            if "cancer" in d.disease_name.lower():
                return d
        return diseases[0]
