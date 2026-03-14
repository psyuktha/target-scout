# agent4target/orchestrator.py
#
# Pipeline Orchestrator — coordinates all agents end-to-end
#
# Full pipeline for one gene:
#
#   Step 0  resolve_gene()     MyGene.info → Ensembl ID
#                                    ↓
#   Step 1  [parallel]         OpenTargetsAgent (Ensembl ID)
#                              PharosAgent      (symbol)
#                              DepMapAgent      (symbol)
#                              PubMedAgent      (symbol)
#                                    ↓
#   Step 2  ScoringAgent       weighted average → aggregate_score
#                                    ↓
#   Step 3  ExplanationAgent   deterministic rationale → explanation
#                                    ↓
#   Output  EvidenceBundle     JSON-serializable
#
# The orchestrator runs Steps 0–3 and handles all errors gracefully.
# If any agent fails, it logs the error and continues with remaining agents.

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

from .agents.depmap       import DepMapAgent
from .agents.opentargets  import OpenTargetsAgent
from .agents.pharos       import PharosAgent
from .agents.pubmed       import PubMedAgent
from .explanation_agent   import ExplanationAgent
from .schemas             import (
    EvidenceBundle,
    GeneResolutionResult,
    PipelineStatus,
)
from .scoring_agent       import ScoringAgent

logger = logging.getLogger(__name__)

# ── MyGene.info URL ───────────────────────────────────────────────────────────
MYGENE_URL = "https://mygene.info/v3/query"


class Orchestrator:
    """
    Runs the full Agent4Target pipeline for one or more genes.

    Usage — single gene:
        orchestrator = Orchestrator()
        bundle = await orchestrator.run("BRCA1")
        print(bundle.aggregate_score)
        print(bundle.model_dump_json(indent=2))

    Usage — multiple genes in parallel:
        bundles = await orchestrator.run_batch(["BRCA1", "KRAS", "EGFR"])

    Custom weights:
        orchestrator = Orchestrator(
            scoring_weights={
                "genetic_evidence":      0.40,
                "druggability_evidence": 0.30,
                "dependency_evidence":   0.20,
                "literature_evidence":   0.10,
            }
        )
    """

    def __init__(
        self,
        scoring_weights:  Optional[dict[str, float]] = None,
        depmap_cache_path: Optional[str] = None,
        disease_id:        str = "EFO_0000616",   # Open Targets cancer code
        disease_term:      str = "cancer",         # PubMed search term
    ):
        self.disease_id        = disease_id
        self.disease_term      = disease_term
        self.scoring_agent     = ScoringAgent(weights=scoring_weights)
        self.explanation_agent = ExplanationAgent()

        # DepMapAgent args (cache path is optional override)
        self._depmap_kwargs = {}
        if depmap_cache_path:
            self._depmap_kwargs["cache_path"] = depmap_cache_path

    # ── Step 0: Gene ID resolution ────────────────────────────────────────────

    async def resolve_gene(self, gene_symbol: str) -> GeneResolutionResult:
        """
        Convert gene symbol to database identifiers via MyGene.info.

        Only Ensembl ID is strictly needed (for Open Targets).
        All other agents use the plain gene symbol directly.

        Returns GeneResolutionResult with ensembl_id=None if lookup fails.
        Pipeline can still run (without Open Targets) in that case.
        """
        logger.info(f"[Orchestrator] Resolving gene: {gene_symbol}")

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    MYGENE_URL,
                    params={
                        "q":       gene_symbol,
                        "species": "human",
                        "fields":  "ensembl.gene,entrezgene,uniprot",
                        "size":    1,
                    }
                )
                response.raise_for_status()
                data = response.json()

            hits = data.get("hits", [])
            if not hits:
                logger.warning(f"[Orchestrator] Gene '{gene_symbol}' not found in MyGene.info")
                return GeneResolutionResult(symbol=gene_symbol)

            hit = hits[0]

            # Ensembl ID can come as dict or list of dicts
            ensembl_raw = hit.get("ensembl", {})
            if isinstance(ensembl_raw, list):
                ensembl_id = ensembl_raw[0].get("gene")
            else:
                ensembl_id = ensembl_raw.get("gene")

            # Entrez ID
            entrez_id = hit.get("entrezgene")
            if entrez_id is not None:
                entrez_id = int(entrez_id)

            # UniProt ID (Swiss-Prot preferred over TrEMBL)
            uniprot_raw = hit.get("uniprot", {})
            if isinstance(uniprot_raw, dict):
                uniprot_id = uniprot_raw.get("Swiss-Prot") or uniprot_raw.get("TrEMBL")
                if isinstance(uniprot_id, list):
                    uniprot_id = uniprot_id[0]
            else:
                uniprot_id = None

            result = GeneResolutionResult(
                symbol=gene_symbol,
                ensembl_id=ensembl_id,
                entrez_id=entrez_id,
                uniprot_id=uniprot_id,
            )
            print(result)

            logger.info(
                f"[Orchestrator] Resolved {gene_symbol}: "
                f"Ensembl={ensembl_id}, Entrez={entrez_id}, UniProt={uniprot_id}"
            )
            return result

        except Exception as e:
            logger.error(f"[Orchestrator] Gene resolution failed for {gene_symbol}: {e}")
            return GeneResolutionResult(symbol=gene_symbol)

    # ── Step 1: Parallel evidence collection ──────────────────────────────────

    async def _collect_evidence(
        self,
        bundle: EvidenceBundle,
        resolution: GeneResolutionResult,
    ) -> EvidenceBundle:
        """
        Run all 4 agents in parallel using asyncio.gather.

        asyncio.gather() starts all 4 coroutines simultaneously.
        If PubMed takes 2s and Open Targets takes 3s, total time ≈ 3s
        (not 5s like sequential). This is the key performance win.

        If any individual agent fails, it returns None (not an exception).
        The bundle continues being built with whatever succeeded.
        """
        bundle.status = PipelineStatus.COLLECTING
        symbol = resolution.symbol

        # ── Wrap each agent call to catch unexpected exceptions ────────────────
        async def safe_opentargets():
            if resolution.ensembl_id is None:
                logger.warning(
                    f"[Orchestrator] Skipping Open Targets for {symbol}: "
                    f"no Ensembl ID"
                )
                bundle.errors.append(
                    "Open Targets skipped — Ensembl ID could not be resolved"
                )
                return None
            try:
                async with OpenTargetsAgent() as agent:
                    return await agent.collect(
                        target_symbol=symbol,
                        ensembl_id=resolution.ensembl_id,
                        disease_id=self.disease_id,
                    )
            except Exception as e:
                logger.error(f"[Orchestrator] OpenTargets error for {symbol}: {e}")
                bundle.errors.append(f"Open Targets error: {e}")
                return None

        async def safe_pharos():
            try:
                async with PharosAgent() as agent:
                    return await agent.collect(target_symbol=symbol)
            except Exception as e:
                logger.error(f"[Orchestrator] PHAROS error for {symbol}: {e}")
                bundle.errors.append(f"PHAROS error: {e}")
                return None

        async def safe_depmap():
            try:
                agent = DepMapAgent(**self._depmap_kwargs)
                return await agent.collect(target_symbol=symbol)
            except Exception as e:
                logger.error(f"[Orchestrator] DepMap error for {symbol}: {e}")
                bundle.errors.append(f"DepMap error: {e}")
                return None

        async def safe_pubmed():
            try:
                async with PubMedAgent(disease_term=self.disease_term) as agent:
                    return await agent.collect(target_symbol=symbol)
            except Exception as e:
                logger.error(f"[Orchestrator] PubMed error for {symbol}: {e}")
                bundle.errors.append(f"PubMed error: {e}")
                return None

        # ── Run all 4 simultaneously ──────────────────────────────────────────
        logger.info(f"[Orchestrator] Starting parallel evidence collection for {symbol}")

        results = await asyncio.gather(
            safe_opentargets(),
            safe_pharos(),
            safe_depmap(),
            safe_pubmed(),
            return_exceptions=False,  # exceptions already caught inside each safe_*
        )

        genetic_ev, druggability_ev, dependency_ev, literature_ev = results

        # Assign to bundle
        bundle.genetic_evidence      = genetic_ev
        bundle.druggability_evidence = druggability_ev
        bundle.dependency_evidence   = dependency_ev
        bundle.literature_evidence   = literature_ev

        n_returned = sum(1 for r in results if r is not None)
        logger.info(
            f"[Orchestrator] {symbol}: {n_returned}/4 agents returned data"
        )

        return bundle

    # ── Full pipeline ─────────────────────────────────────────────────────────

    async def run(self, gene_symbol: str) -> EvidenceBundle:
        """
        Run the complete pipeline for one gene.

        Args:
            gene_symbol: e.g. "BRCA1", "KRAS", "EGFR"

        Returns:
            Fully populated EvidenceBundle with score and explanation.
            Never raises — errors are captured in bundle.errors.
        """
        gene_symbol = gene_symbol.strip().upper()
        logger.info(f"[Orchestrator] ══ Starting pipeline for {gene_symbol} ══")

        # Initialize empty bundle
        bundle = EvidenceBundle(
            target_symbol=gene_symbol,
            status=PipelineStatus.PENDING,
        )

        try:
            # ── Step 0: Resolve gene IDs ──────────────────────────────────────
            resolution = await self.resolve_gene(gene_symbol)
            bundle.target_ensembl_id = resolution.ensembl_id

            # ── Step 1: Collect evidence (parallel) ───────────────────────────
            bundle = await self._collect_evidence(bundle, resolution)

            # ── Step 2: Score ─────────────────────────────────────────────────
            bundle = self.scoring_agent.score(bundle)

            # ── Step 3: Explain ───────────────────────────────────────────────
            bundle = self.explanation_agent.explain(bundle)

            # ── Finalize ──────────────────────────────────────────────────────
            bundle.status       = PipelineStatus.DONE
            bundle.completed_at = datetime.now(timezone.utc)

            logger.info(
                f"[Orchestrator] ══ {gene_symbol} complete: "
                f"score={bundle.aggregate_score:.3f}, "
                f"confidence={bundle.explanation.confidence_level.value if bundle.explanation else 'N/A'} ══"
            )

        except Exception as e:
            logger.error(f"[Orchestrator] Pipeline failed for {gene_symbol}: {e}")
            bundle.status = PipelineStatus.FAILED
            bundle.errors.append(f"Pipeline error: {e}")
            bundle.completed_at = datetime.now(timezone.utc)

        return bundle

    async def run_batch(
        self,
        gene_symbols: list[str],
        max_concurrent: int = 3,
    ) -> list[EvidenceBundle]:
        """
        Run the pipeline for multiple genes.

        Args:
            gene_symbols:   List of gene symbols, e.g. ["BRCA1", "KRAS"]
            max_concurrent: Max genes processed simultaneously (default 3)
                            Higher = faster but more API pressure.
                            Keep at 3–5 to be a good API citizen.

        Returns:
            List of EvidenceBundle, one per gene, in the same order as input.
        """
        logger.info(
            f"[Orchestrator] Starting batch: {len(gene_symbols)} genes, "
            f"max_concurrent={max_concurrent}"
        )

        # Semaphore limits how many genes run simultaneously
        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_with_semaphore(gene: str) -> EvidenceBundle:
            async with semaphore:
                return await self.run(gene)

        results = await asyncio.gather(
            *[run_with_semaphore(gene) for gene in gene_symbols],
            return_exceptions=False,
        )

        # Sort by score descending (best targets first)
        results_sorted = sorted(
            results,
            key=lambda b: b.aggregate_score or 0.0,
            reverse=True,
        )

        logger.info(
            f"[Orchestrator] Batch complete. "
            f"Top target: {results_sorted[0].target_symbol} "
            f"(score={results_sorted[0].aggregate_score:.3f})"
        )

        return results_sorted
