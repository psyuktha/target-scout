# LangGraph-based Pipeline Orchestrator
#
# The pipeline is a directed acyclic graph (DAG) with 4 nodes:
#
#   [resolve] → [collect] → [score] → [explain] → END
#
# Each node is a pure async function that takes PipelineState
# and returns a partial update to that state.

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, TypedDict

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from .agents.depmap import DepMapAgent
from .agents.opentargets import OpenTargetsAgent
from .agents.pharos import PharosAgent
from .agents.pubmed import PubMedAgent
from .explanation_agent import ExplanationAgent
from .schemas import (
    DependencyEvidence,
    DruggabilityEvidence,
    EvidenceBundle,
    GeneResolutionResult,
    GeneticEvidence,
    LiteratureEvidence,
    PipelineStatus,
)
from .scoring_agent import ScoringAgent
from .symbols import normalize_gene

logger = logging.getLogger(__name__)

# Progress callback: emit(event_name, data). Passed through config["configurable"]["emit"]
# so the nodes themselves stay free of any UI/transport concerns.
Emit = Callable[[str, dict[str, Any]], None]

MYGENE_URL = "https://mygene.info/v3/query"

def _emit(config: RunnableConfig | None, event: str, data: dict[str, Any]) -> None:
    """Send a progress event if a callback was supplied. Never lets a callback break a run."""
    emit = ((config or {}).get("configurable") or {}).get("emit")
    if emit is None:
        return
    try:
        emit(event, data)
    except Exception:  # noqa: BLE001 - a broken listener must not fail the pipeline
        logger.exception("[emit] callback raised for event %r", event)


@contextmanager
def _step(config: RunnableConfig | None, step: str, round_: int = 1) -> Iterator[dict[str, str]]:
    """Emit step_start / step_end (with duration) around a node body."""
    _emit(config, "step_start", {"step": step, "round": round_})
    started = time.perf_counter()
    info = {"summary": ""}
    yield info
    _emit(
        config,
        "step_end",
        {
            "step": step,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "summary": info["summary"],
        },
    )


class PipelineState(TypedDict, total=False):
    # Input
    gene_symbol:   str
    disease_id:    str
    disease_term:  str

    # Set by resolve node
    resolution:    GeneResolutionResult

    # Set by collect node
    bundle:        EvidenceBundle

    # Set by score node (bundle is updated in-place, but we re-set it)
    # Set by explain node (same)
    errors:        list[str]

async def resolve_node(
    state: PipelineState, config: RunnableConfig
) -> dict[str, Any]:
    """
    Node 1: Resolve gene symbol → database identifiers via MyGene.info.

    Input:  state["gene_symbol"]
    Output: state["resolution"] — GeneResolutionResult with Ensembl ID

    If lookup fails, resolution.ensembl_id = None.
    Pipeline continues — Open Targets will be skipped, others proceed.
    """
    gene_symbol = state["gene_symbol"]
    logger.info(f"[resolve_node] Resolving: {gene_symbol}")

    with _step(config, "resolve") as info:
        result = await _resolve(gene_symbol)
        res = result["resolution"]
        info["summary"] = (
            f"Ensembl ID {res.ensembl_id}" if res.ensembl_id else "gene could not be resolved"
        )
    return result


async def _resolve(gene_symbol: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                MYGENE_URL,
                params={
                    "q":       gene_symbol,
                    "species": "human",
                    "fields":  "ensembl.gene,entrezgene,uniprot",
                    "size":    1,
                },
            )
            response.raise_for_status()
            data = response.json()

        hits = data.get("hits", [])
        if not hits:
            logger.warning(f"[resolve_node] '{gene_symbol}' not found in MyGene.info")
            return {"resolution": GeneResolutionResult(symbol=gene_symbol)}

        hit = hits[0]

        # Ensembl ID can be dict or list of dicts
        ensembl_raw = hit.get("ensembl", {})
        if isinstance(ensembl_raw, list):
            ensembl_id = ensembl_raw[0].get("gene")
        else:
            ensembl_id = ensembl_raw.get("gene")

        entrez_id = hit.get("entrezgene")
        if entrez_id is not None:
            entrez_id = int(entrez_id)

        uniprot_raw = hit.get("uniprot", {})
        if isinstance(uniprot_raw, dict):
            uniprot_id = uniprot_raw.get("Swiss-Prot") or uniprot_raw.get("TrEMBL")
            if isinstance(uniprot_id, list):
                uniprot_id = uniprot_id[0]
        else:
            uniprot_id = None

        resolution = GeneResolutionResult(
            symbol=gene_symbol,
            ensembl_id=ensembl_id,
            entrez_id=entrez_id,
            uniprot_id=uniprot_id,
        )

        logger.info(
            f"[resolve_node] {gene_symbol} → "
            f"Ensembl={ensembl_id}, Entrez={entrez_id}"
        )
        return {"resolution": resolution}

    except Exception as e:
        logger.error(f"[resolve_node] Failed for {gene_symbol}: {e}")
        return {
            "resolution": GeneResolutionResult(symbol=gene_symbol),
            "errors":     [f"Gene resolution failed: {e}"],
        }


async def collect_node(
    state: PipelineState, config: RunnableConfig
) -> dict[str, Any]:
    """
    Node 2: Run all 4 evidence agents in parallel.

    Input:  state["resolution"], state["gene_symbol"]
    Output: state["bundle"] — EvidenceBundle with all available evidence

    All 4 agents start simultaneously via asyncio.gather.
    If any individual agent fails, it returns None — others continue.
    The bundle is always returned even if some evidence is missing.
    """
    resolution  = state["resolution"]
    gene_symbol = state["gene_symbol"]
    disease_id  = state.get("disease_id",  "EFO_0000616")
    disease_term = state.get("disease_term", "cancer")

    logger.info(f"[collect_node] Starting parallel evidence collection for {gene_symbol}")

    bundle = EvidenceBundle(
        target_symbol=gene_symbol,
        target_ensembl_id=resolution.ensembl_id,
        status=PipelineStatus.COLLECTING,
        # Warnings raised earlier (e.g. the resolver was unreachable) belong on the bundle.
        errors=list(state.get("errors", [])),
    )
    with _step(config, "collect") as info:
        await _collect_into(bundle, resolution, gene_symbol, disease_id, disease_term)
        info["summary"] = f"{bundle.n_sources()}/4 sources returned data"

    return {"bundle": bundle}


async def _collect_into(
    bundle: EvidenceBundle,
    resolution: GeneResolutionResult,
    gene_symbol: str,
    disease_id: str,
    disease_term: str,
) -> None:

    async def run_opentargets() -> GeneticEvidence | None:
        if not resolution.ensembl_id:
            bundle.errors.append(
                "Open Targets skipped — Ensembl ID could not be resolved"
            )
            return None
        try:
            async with OpenTargetsAgent() as agent:
                return await agent.collect(
                    target_symbol=gene_symbol,
                    ensembl_id=resolution.ensembl_id,
                    disease_id=disease_id,
                )
        except Exception as e:
            logger.error(f"[collect_node] OpenTargets failed: {e}")
            bundle.errors.append(f"Open Targets error: {e}")
            return None

    async def run_pharos() -> DruggabilityEvidence | None:
        try:
            async with PharosAgent() as agent:
                return await agent.collect(target_symbol=gene_symbol)
        except Exception as e:
            logger.error(f"[collect_node] PHAROS failed: {e}")
            bundle.errors.append(f"PHAROS error: {e}")
            return None

    async def run_depmap() -> DependencyEvidence | None:
        try:
            agent = DepMapAgent()
            return await agent.collect(target_symbol=gene_symbol)
        except Exception as e:
            logger.error(f"[collect_node] DepMap failed: {e}")
            bundle.errors.append(f"DepMap error: {e}")
            return None

    async def run_pubmed() -> LiteratureEvidence | None:
        try:
            async with PubMedAgent(disease_term=disease_term) as agent:
                return await agent.collect(target_symbol=gene_symbol)
        except Exception as e:
            logger.error(f"[collect_node] PubMed failed: {e}")
            bundle.errors.append(f"PubMed error: {e}")
            return None

    genetic_ev, druggability_ev, dependency_ev, literature_ev = await asyncio.gather(
        run_opentargets(),
        run_pharos(),
        run_depmap(),
        run_pubmed(),
    )

    bundle.genetic_evidence      = genetic_ev
    bundle.druggability_evidence = druggability_ev
    bundle.dependency_evidence   = dependency_ev
    bundle.literature_evidence   = literature_ev

    n = bundle.n_sources()
    logger.info(f"[collect_node] {gene_symbol}: {n}/4 agents returned data")


def score_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node 3: Compute aggregate_score from collected evidence.

    Input:  state["bundle"] (with evidence slots filled)
    Output: state["bundle"] (with aggregate_score + score_breakdown added)

    Synchronous — ScoringAgent does no I/O.
    LangGraph supports both sync and async nodes.
    """
    bundle = state["bundle"]
    logger.info(f"[score_node] Scoring {bundle.target_symbol}")

    with _step(config, "score") as info:
        bundle = ScoringAgent().score(bundle)
        info["summary"] = (
            f"aggregate score {bundle.aggregate_score:.3f}"
            if bundle.aggregate_score is not None
            else "not scored"
        )

    return {"bundle": bundle}


def explain_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node 4: Generate structured explanation from scored bundle.

    Input:  state["bundle"] (with aggregate_score set)
    Output: state["bundle"] (with explanation field added)

    Synchronous — ExplanationAgent does no I/O, pure computation.
    """
    bundle = state["bundle"]
    logger.info(f"[explain_node] Explaining {bundle.target_symbol}")

    with _step(config, "explain") as info:
        bundle = ExplanationAgent().explain(bundle)
        bundle.completed_at = datetime.now(UTC)
        info["summary"] = f"tier {bundle.tier()}"

    return {"bundle": bundle}

def build_pipeline() -> Any:
    """
    Construct and compile the LangGraph pipeline.
    Returns a compiled graph ready to invoke.
    """
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("resolve", resolve_node)
    graph.add_node("collect", collect_node)
    graph.add_node("score",   score_node)
    graph.add_node("explain", explain_node)

    # execution order
    graph.set_entry_point("resolve")
    graph.add_edge("resolve", "collect")
    graph.add_edge("collect", "score")
    graph.add_edge("score",   "explain")
    graph.add_edge("explain", END)

    return graph.compile()

class Orchestrator:
    """
    LangGraph-based orchestrator for the Agent4Target pipeline.

    Builds and runs the 4-node DAG:
        resolve → collect → score → explain

    Usage:
        orch = Orchestrator()
        bundle = await orch.run("BRCA1")
        print(bundle.aggregate_score)

    For several genes use agent4target.service.analyze_many().
    """

    def __init__(
        self,
        disease_id:   str = "EFO_0000616",
        disease_term: str = "cancer",
    ):
        self.disease_id   = disease_id
        self.disease_term = disease_term
        self.pipeline     = build_pipeline()

    async def run(self, gene_symbol: str, emit: Emit | None = None) -> EvidenceBundle:
        """
        Run the full pipeline for one gene.

        Args:
            gene_symbol: e.g. "BRCA1"
            emit:        optional progress callback, emit(event_name, data)

        Returns:
            Fully populated EvidenceBundle.
            Source failures never raise; they are reported in bundle.errors.

        Raises:
            InvalidInputError: the symbol is malformed (see agent4target.symbols).
        """
        gene_symbol = normalize_gene(gene_symbol)
        logger.info(f"[Orchestrator] ══ Starting pipeline for {gene_symbol} ══")

        initial_state: PipelineState = {
            "gene_symbol":  gene_symbol,
            "disease_id":   self.disease_id,
            "disease_term": self.disease_term,
            "errors":       [],
        }

        try:
            final_state = await self.pipeline.ainvoke(
                initial_state, config={"configurable": {"emit": emit}}
            )
            bundle: EvidenceBundle = final_state["bundle"]

            logger.info(
                f"[Orchestrator] ══ {gene_symbol} complete: "
                f"score={bundle.aggregate_score:.3f}, "
                f"confidence="
                f"{bundle.explanation.confidence_level.value if bundle.explanation else 'N/A'}"
                f" ══"
            )
            return bundle

        except Exception as e:
            logger.error(f"[Orchestrator] Pipeline failed for {gene_symbol}: {e}")
            # Return a failed bundle rather than raising
            bundle = EvidenceBundle(
                target_symbol=gene_symbol,
                status=PipelineStatus.FAILED,
                errors=[f"Pipeline error: {e}"],
                completed_at=datetime.now(UTC),
            )
            return bundle

    def print_graph(self) -> None:
        """Print the pipeline DAG as a Mermaid diagram."""
        print(self.pipeline.get_graph().draw_mermaid())
