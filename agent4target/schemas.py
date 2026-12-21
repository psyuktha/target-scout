from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, PlainSerializer, model_validator


def as_utc(moment: datetime) -> datetime:
    """The same instant as an aware UTC datetime. A naive value is taken to already be UTC."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def iso_z(moment: datetime, timespec: str = "auto") -> str:
    """ISO 8601 in UTC with a trailing Z, e.g. 2026-12-20T12:00:00Z."""
    return as_utc(moment).isoformat(timespec=timespec).replace("+00:00", "Z")


def utc_now() -> datetime:
    return datetime.now(UTC)


# Every timestamp in a bundle is aware UTC in memory and "...Z" in JSON, whatever it was built
# from. Older recordings stored naive UTC (datetime.utcnow); they load as UTC unchanged.
UTCDateTime = Annotated[
    datetime,
    AfterValidator(as_utc),
    PlainSerializer(iso_z, return_type=str, when_used="json"),
]

# Single source of truth for the confidence-tier cut-offs (score >= threshold).
HIGH_THRESHOLD = 0.65
MEDIUM_THRESHOLD = 0.35

Tier = Literal["HIGH", "MEDIUM", "LOW"]


class EvidenceSource(str, Enum):
    """
    Identifies which database produced a piece of evidence.
    Used for tagging each evidence item with its origin.
    """
    OPEN_TARGETS = "open_targets"   # Open Targets Platform
    PHAROS       = "pharos"         # NIH PHAROS database
    DEPMAP       = "depmap"         # Broad Institute DepMap
    PUBMED       = "pubmed"         # NCBI PubMed / OpenAlex


class EvidenceType(str, Enum):
    """
    Classifies the biological nature of evidence.
    Each evidence item is tagged with one of these to indicate
    """
    GENETIC_ASSOCIATION = "genetic_association"
    # Open Targets: "Is this gene genetically linked to disease?"

    DRUG_TARGET         = "drug_target"
    # PHAROS: "Has anyone tried to make a drug for this gene?"

    DEPENDENCY_SCORE    = "dependency_score"
    # DepMap: "Do cancer cells need this gene to survive?"

    LITERATURE          = "literature"
    # PubMed: "How much do scientists know about this gene?"


class DevelopmentLevel(str, Enum):
    """
    PHAROS Target Development Level (TDL).

    Scoring mapping (used in DruggabilityEvidence):
        Tclin  →  1.00  (approved drug exists — maximum confidence)
        Tchem  →  0.70  (active compounds known — good signal)
        Tbio   →  0.40  (biologically studied — moderate signal)
        Tdark  →  0.10  (almost nothing known — very weak signal)
    """
    TCLIN = "Tclin"   # Clinical drug exists (FDA approved or in trials)
    TCHEM = "Tchem"   # Active chemical compounds known
    TBIO  = "Tbio"    # Biologically characterized, no chemical tools
    TDARK = "Tdark"   # Dark — very little known about this protein


class ConfidenceLevel(str, Enum):
    """
    Human-readable confidence tier for the final aggregate score.

    Assigned by ExplanationAgent based on aggregate_score value:
        score >= 0.65  →  HIGH
        score >= 0.35  →  MEDIUM
        score <  0.35  →  LOW
    """
    HIGH   = "high"
    MEDIUM = "medium"
    LOW    = "low"


class PipelineStatus(str, Enum):
    """
    Tracks the current execution stage of the orchestrator
    """
    PENDING    = "pending"      # Created, no agents started yet
    COLLECTING = "collecting"   # Agents fetching data in parallel
    SCORING    = "scoring"      # ScoringAgent computing weights
    EXPLAINING = "explaining"   # ExplanationAgent generating rationale
    DONE       = "done"         # All stages completed successfully
    FAILED     = "failed"       # Unrecoverable error — partial results

class EvidenceItem(BaseModel):
    """
    Abstract base for all evidence types.
    """
    source: EvidenceSource
    evidence_type: EvidenceType
    score: float = Field(ge=0.0, le=1.0)
    raw_value: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieved_at: UTCDateTime = Field(default_factory=utc_now)

class DiseaseAssociation(BaseModel):
    """
    A single disease gene association row from Open Targets.
    Stored as a list inside GeneticEvidence.all_associations.
    """

    disease_id: str
    disease_name: str
    score: float

# =============================================================================
# SCORE FORMULA:
#   best_score    = associations[0].score  (highest scoring disease)
#   breadth_bonus = min(0.15, log1p(n_diseases) / log1p(20) * 0.15)
#   score         = clamp(best_score + breadth_bonus)
#
#   Rationale: a gene linked to 10 diseases is stronger evidence
#   than one linked to only 1 disease, even at the same top score.
#   Breadth bonus is capped at 0.15 so it never dominates the result.
# =============================================================================

class GeneticEvidence(EvidenceItem):
    """
    Evidence from Open Targets Platform.
    Captures genetic disease-gene associations.
    """
    source:        EvidenceSource = EvidenceSource.OPEN_TARGETS
    evidence_type: EvidenceType   = EvidenceType.GENETIC_ASSOCIATION
    top_disease_id: str
    top_disease_name: str
    top_disease_score: float
    all_associations: list[DiseaseAssociation] = Field(default_factory=list)
    n_diseases: int = 0

# =============================================================================
# SCORE FORMULA:
#   level_scores = {Tclin: 1.0, Tchem: 0.7, Tbio: 0.4, Tdark: 0.1}
#   base         = level_scores[development_level]
#   drug_bonus   = min(0.08, n_drugs   * 0.02)
#   dis_bonus    = min(0.05, n_diseases * 0.002)
#   score        = clamp(base + drug_bonus + dis_bonus)
#
#   Rationale: development level is the primary signal. Small bonuses
#   for drug count and disease breadth — capped so they cannot push
#   a Tdark target above a Tbio target regardless of counts.
# =============================================================================

class DruggabilityEvidence(EvidenceItem):
    """
    Evidence from PHAROS.
    Captures target development status and druggability history.
    """

    source:        EvidenceSource = EvidenceSource.PHAROS
    evidence_type: EvidenceType   = EvidenceType.DRUG_TARGET
    development_level: DevelopmentLevel
    protein_name: str | None = None
    n_ligands: int = 0
    n_drugs: int = 0
    n_diseases: int = 0

# =============================================================================
# SCORE FORMULA:
#   dep_frac  = n_dependent_lines / n_total_lines
#   sel_frac  = n_strongly_selective / n_total_lines
#   penalty   = 0.25 if is_common_essential else 0.0
#   raw       = (0.6 * dep_frac) + (0.4 * sel_frac)
#   score     = clamp(raw - penalty)
#
#   Rationale:
#   - Dependency fraction is the primary signal (60% weight)
#   - Strongly selective lines add quality signal (40% weight)
#   - Common essential penalty (-0.25) because a gene required
#     by ALL cells (including healthy) is dangerous to drug —
#     it would cause broad toxicity, not cancer-specific killing
# =============================================================================

class DependencyEvidence(EvidenceItem):
    """
    Evidence from DepMap (Dependency Map, Broad Institute).
    Captures CRISPR-based cancer cell line dependency data.
    """

    source:        EvidenceSource = EvidenceSource.DEPMAP
    evidence_type: EvidenceType   = EvidenceType.DEPENDENCY_SCORE
    dataset: str = "Chronos_Combined"
    n_dependent_lines: int
    n_total_lines: int
    n_strongly_selective: int = 0
    is_common_essential: bool = False
    dependency_fraction: float = Field(ge=0.0, le=1.0)
    selectivity_fraction: float = Field(default=0.0, ge=0.0, le=1.0)

# =============================================================================
# SCORE FORMULA:
#   score = clamp(log1p(n_publications) / log1p(100_000))
#
#   Why log scale? The difference between 1 and 10 papers is meaningful.
#   The difference between 15,000 and 15,010 papers is not.
#   Log scale compresses large numbers so they don't dominate.
#
#   Calibration reference:
#     0 papers      →  0.000
#     10 papers     →  0.207
#     100 papers    →  0.414
#     1,000 papers  →  0.600
#     10,000 papers →  0.800
#     100,000 papers → 1.000
# =============================================================================

class LiteratureEvidence(EvidenceItem):
    """
    Evidence from PubMed (via NCBI E-utilities) and OpenAlex.
    Captures publication volume and topical content of literature.
    """

    source:        EvidenceSource = EvidenceSource.PUBMED
    evidence_type: EvidenceType   = EvidenceType.LITERATURE
    n_publications: int
    pmids: list[str] = Field(default_factory=list)
    query_used: str | None = None
    top_concepts: list[str] = Field(default_factory=list)
    cancer_types_mentioned: list[str] = Field(default_factory=list)
    n_papers_analyzed: int = 0
    summary: str | None = None

class StructuredExplanation(BaseModel):
    """
    Fully traceable explanation of why a target received its score.
    Generated deterministically from EvidenceBundle data.
    """

    target_symbol: str
    overall_assessment: str
    # Single sentence verdict summarizing the target's evidence profile.
    # Constructed from aggregate_score and confidence_level.

    confidence_level: ConfidenceLevel
    # HIGH / MEDIUM / LOW — derived from aggregate_score thresholds.

    score_rationale: dict[str, str] = Field(default_factory=dict)
    # Maps each evidence source to a plain-English explanation of why it received its specific score.
    # Key = source name (matching EvidenceBundle field names)
    # Value = one-paragraph explanation with numbers
    # Example:
    # {
    #   "genetic_evidence":
    #       "Associated with 8 diseases. Strongest: breast carcinoma
    #        (0.98). Breadth bonus of 0.08 applied for multi-disease
    #        association.",
    #   "druggability_evidence":
    #       "Development level Tclin — 4 approved drugs already
    #        target this protein. Drug bonus +0.08 applied.",
    #   "dependency_evidence":
    #       "Dependent in 187/1086 cancer cell lines (17.2%).
    #        Weak essentiality signal — likely tumor suppressor
    #        not oncogene.",
    #   "literature_evidence":
    #       "15,420 publications found. Extremely well studied.
    #        Literature covers: breast cancer, ovarian cancer,
    #        DNA repair, PARP inhibitors."
    # }

    supporting_evidence: list[str] = Field(default_factory=list)
    # Key facts extracted from evidence as a flat list of strings.
    # Each item is one concrete, numbered fact.
    # Used for quick scanning — researcher sees the highlights
    # without reading the full rationale.
    # Example:
    # [
    #   "Genetic association with breast carcinoma: 0.98",
    #   "PHAROS level: Tclin (4 approved drugs)",
    #   "Dependent in 187/1086 cancer cell lines (17.2%)",
    #   "15,420 PubMed publications",
    #   "Literature covers: breast cancer, ovarian cancer, DNA repair"
    # ]

    caveats: list[str] = Field(default_factory=list)
    # Warnings and red flags found in the evidence.
    # Each caveat is one sentence describing a specific concern.
    # Examples:
    # [
    #   "Weak DepMap signal (0.112) — likely tumor suppressor. Cancer cells may not depend on this gene.",
    #   "Common essential gene — required by most cell types.",
    #   "Sparse literature (12 papers) — understudied target.",
    #   "Only 1 of 4 evidence sources returned data - PHAROS and DepMap unavailable during this run."
    # ]

    diseases_summary: str | None = None
    # Example:
    #   "Associated with 8 cancers including breast (0.98), ovarian (0.76), and cervical (0.61) carcinoma."

class EvidenceBundle(BaseModel):
    """
    Complete evidence package for one candidate therapeutic target.
    The primary output object of the Agent4Target pipeline.
    """
    target_symbol: str
    target_ensembl_id: str | None = None
    genetic_evidence: GeneticEvidence | None = None
    druggability_evidence: DruggabilityEvidence | None = None
    dependency_evidence: DependencyEvidence | None = None
    literature_evidence: LiteratureEvidence | None = None
    synthetic_lethality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pathway_actionability: float | None = Field(default=None, ge=0.0, le=1.0)

    # Computed by ScoringAgent
    aggregate_score: float | None = Field(default=None, ge=0.0, le=1.0)
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    scoring_result: dict[str, Any] | None = None

    # Computed by ExplanationAgent
    explanation: StructuredExplanation | None = None

    # Pipeline tracking
    status: PipelineStatus = PipelineStatus.PENDING
    errors: list[str] = Field(default_factory=list)
    created_at: UTCDateTime = Field(default_factory=utc_now)
    completed_at: UTCDateTime | None = None
    metadata: dict[str, Any] | None = Field(default_factory=dict)

    def all_evidence(self) -> list[EvidenceItem]:
        """
        Returns all non-None evidence items as a flat list.
        Used by ScoringAgent to iterate over available evidence without needing to check each slot individually.
        """
        candidates = [
            self.genetic_evidence,
            self.druggability_evidence,
            self.dependency_evidence,
            self.literature_evidence,
        ]
        return [e for e in candidates if e is not None]

    def n_sources(self) -> int:
        """
        How many evidence sources returned data.
        Used in ExplanationAgent to flag incomplete evidence.
        """
        return len(self.all_evidence())

    def is_complete(self) -> bool:
        """
        True only if ALL 4 sources returned data.
        """
        return self.n_sources() == 4

    def missing_sources(self) -> list[str]:
        """
        Returns field names of evidence slots that are None.
        """
        all_fields = {
            "genetic_evidence":      self.genetic_evidence,
            "druggability_evidence": self.druggability_evidence,
            "dependency_evidence":   self.dependency_evidence,
            "literature_evidence":   self.literature_evidence,
        }
        return [name for name, val in all_fields.items() if val is None]

    def confidence_tier(self) -> ConfidenceLevel | None:
        """
        Converts aggregate_score to a ConfidenceLevel enum value.

        Thresholds:
            >= 0.65  →  HIGH
            >= 0.35  →  MEDIUM
            <  0.35  →  LOW
        """
        if self.aggregate_score is None:
            return None
        if self.aggregate_score >= HIGH_THRESHOLD:
            return ConfidenceLevel.HIGH
        if self.aggregate_score >= MEDIUM_THRESHOLD:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW

    def tier(self) -> Tier | None:
        """The confidence tier as "HIGH" / "MEDIUM" / "LOW" (None if not scored)."""
        level = self.confidence_tier()
        if level is None:
            return None
        if level is ConfidenceLevel.HIGH:
            return "HIGH"
        if level is ConfidenceLevel.MEDIUM:
            return "MEDIUM"
        return "LOW"

    def duration_seconds(self) -> float | None:
        """
        Total pipeline duration in seconds.
        Returns None if pipeline has not completed yet.
        """
        if self.completed_at is None:
            return None
        return (self.completed_at - self.created_at).total_seconds()

class GeneResolutionResult(BaseModel):
    """
    All database identifiers for a gene, resolved from its symbol.

    Produced by MyGene.info lookup at pipeline start.
    Passed to all agents so each uses the identifier it needs.
    """

    symbol: str
    ensembl_id: str | None = None
    entrez_id: int | None = None
    uniprot_id: str | None = None
    resolution_succeeded: bool = True

    @model_validator(mode="after")
    def set_resolution_status(self) -> GeneResolutionResult:
        """
        Automatically set resolution_succeeded = False
        if no Ensembl ID was found.
        """
        if self.ensembl_id is None:
            self.resolution_succeeded = False
        return self


class GeneSummary(BaseModel):
    """
    One row of a multi-gene comparison.

    A source score of None means that source returned no data. It is NOT zero.
    """

    gene: str
    tier: Tier | None = None
    aggregate_score: float | None = Field(default=None, ge=0.0, le=1.0)
    genetic_score: float | None = Field(default=None, ge=0.0, le=1.0)
    druggability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    dependency_score: float | None = Field(default=None, ge=0.0, le=1.0)
    literature_score: float | None = Field(default=None, ge=0.0, le=1.0)
    errors: list[str] = Field(default_factory=list)

    @classmethod
    def from_bundle(cls, bundle: EvidenceBundle) -> GeneSummary:
        def score(item: EvidenceItem | None) -> float | None:
            return item.score if item is not None else None

        return cls(
            gene=bundle.target_symbol,
            tier=bundle.tier(),
            aggregate_score=bundle.aggregate_score,
            genetic_score=score(bundle.genetic_evidence),
            druggability_score=score(bundle.druggability_evidence),
            dependency_score=score(bundle.dependency_evidence),
            literature_score=score(bundle.literature_evidence),
            errors=list(bundle.errors),
        )


class TargetReport(BaseModel):
    """One scored gene with its explanation, as returned by the MCP `score_target` tool."""

    summary: GeneSummary
    target_type: str | None = None
    assessment: str | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    diseases_summary: str | None = None

    @classmethod
    def from_bundle(cls, bundle: EvidenceBundle) -> TargetReport:
        explanation = bundle.explanation
        target_type = bundle.scoring_result.get("target_type") if bundle.scoring_result else None
        return cls(
            summary=GeneSummary.from_bundle(bundle),
            target_type=str(target_type) if target_type is not None else None,
            assessment=explanation.overall_assessment if explanation else None,
            supporting_evidence=list(explanation.supporting_evidence) if explanation else [],
            caveats=list(explanation.caveats) if explanation else [],
            diseases_summary=explanation.diseases_summary if explanation else None,
        )


class ComparisonResult(BaseModel):
    """Ranked comparison of several genes (best first): `compare_targets` and POST /api/compare."""

    results: list[GeneSummary]

