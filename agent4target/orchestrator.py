# LangGraph-based pipeline orchestrator
#
#   resolve -> plan -> collect -> score -> reflect --accept--> explain -> END
#                        ^                    |
#                        +------ retry -------+     (at most MAX_EXTRA_ROUNDS extra rounds)
#
# With use_llm off, plan and reflect are silent pass-throughs (plan = every source,
# reflect = accept), so the graph behaves like the original four-step pipeline.
#
# Each node is an async function of (state, config) returning a partial state update. Progress
# events and the LLM client arrive through config["configurable"], never through the state.

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from . import events
from .agents.depmap import DepMapAgent
from .agents.opentargets import OpenTargetsAgent
from .agents.pharos import PharosAgent
from .agents.pubmed import PubMedAgent
from .events import Emit
from .explanation_agent import ExplanationAgent
from .fixtures import NoFixtureError, has_fixture, load_fixture
from .fixtures import data_mode as resolve_data_mode
from .llm import LLM
from .planner import plan_node
from .reflect import MAX_EXTRA_ROUNDS, llm_explain, reflect_node
from .schemas import (
    EvidenceBundle,
    EvidenceItem,
    GeneResolutionResult,
    PipelineStatus,
)
from .scoring_agent import ScoringAgent
from .sources import LABELS, SLOTS, SOURCE_NAMES, SourceName
from .state import PipelineState
from .symbols import GeneNotFoundError, normalize_gene
from .tracing import enable_tracing

logger = logging.getLogger(__name__)

__all__ = ["Emit", "Orchestrator", "PipelineState", "build_pipeline"]

MYGENE_URL = "https://mygene.info/v3/query"


async def resolve_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node: resolve gene symbol -> database identifiers via MyGene.info.

    Input:  state["gene_symbol"]
    Output: state["resolution"] — GeneResolutionResult with Ensembl ID

    If lookup fails, resolution.ensembl_id = None.
    Pipeline continues — Open Targets will be skipped, others proceed.
    """
    gene_symbol = state["gene_symbol"]
    logger.info(f"[resolve_node] Resolving: {gene_symbol}")

    with events.step(config, "resolve") as info:
        if state.get("data_mode") == "fixtures":
            recorded = load_fixture(gene_symbol)
            result: dict[str, Any] = {
                "resolution": GeneResolutionResult(
                    symbol=gene_symbol, ensembl_id=recorded.target_ensembl_id
                ),
                "resolution_status": "found",
            }
        else:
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
                    "scope":   "symbol",  # match symbol fields only, not names or descriptions
                    "species": "human",
                    "fields":  "symbol,ensembl.gene,entrezgene,uniprot",
                    # scope=symbol still returns aliases and near matches (EGFR also lists
                    # EGILA; HER2 returns ERBB2), so ask for several and pick the exact one.
                    "size":    10,
                },
            )
            response.raise_for_status()
            data = response.json()

        hits = data.get("hits", [])
        if not hits:
            logger.warning(f"[resolve_node] '{gene_symbol}' not found in MyGene.info")
            return {
                "resolution": GeneResolutionResult(symbol=gene_symbol),
                "resolution_status": "not_found",
            }

        # Resolution must be exact: MyGene also resolves aliases (HER2 -> ERBB2), but the other
        # sources are queried by symbol, so an alias would mix two different identities.
        wanted = gene_symbol.upper()
        hit = next(
            (h for h in hits if isinstance(h.get("symbol"), str) and h["symbol"].upper() == wanted),
            None,
        )
        if hit is None:
            returned = hits[0].get("symbol")
            logger.warning(
                f"[resolve_node] '{gene_symbol}' is not an official symbol (MyGene: {returned})"
            )
            return {
                "resolution": GeneResolutionResult(symbol=gene_symbol),
                "resolution_status": "not_found",
                "errors": [
                    f"'{gene_symbol}' is not an official gene symbol "
                    f"(MyGene resolves it to {returned}); use {returned}"
                ],
            }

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
        return {"resolution": resolution, "resolution_status": "found"}

    except Exception as e:
        logger.error(f"[resolve_node] Failed for {gene_symbol}: {e}")
        return {
            "resolution": GeneResolutionResult(symbol=gene_symbol),
            "resolution_status": "unavailable",
            "errors":     [f"Gene resolution failed: {e}"],
        }


def _drop_errors_for(bundle: EvidenceBundle, sources: list[SourceName]) -> None:
    """Forget earlier warnings about sources that are about to be queried again."""
    labels = tuple(LABELS[s] for s in sources)
    bundle.errors = [e for e in bundle.errors if not e.startswith(labels)]


async def _collect_sources(
    bundle: EvidenceBundle,
    resolution: GeneResolutionResult,
    state: PipelineState,
    sources: list[SourceName],
    config: RunnableConfig,
) -> None:
    """Query only `sources`, merge what comes back into `bundle`, and emit per-source events."""
    gene_symbol = state["gene_symbol"]
    disease_id = state.get("disease_id", "EFO_0000616")
    disease_term = state.get("disease_term", "cancer")

    async def fetch(source: SourceName) -> EvidenceItem | None:
        if state.get("data_mode") == "fixtures":
            slot: EvidenceItem | None = getattr(load_fixture(gene_symbol), SLOTS[source])
            return slot
        if source == "open_targets":
            async with OpenTargetsAgent() as ot:
                return await ot.collect(
                    target_symbol=gene_symbol,
                    ensembl_id=resolution.ensembl_id or "",
                    disease_id=disease_id,
                )
        if source == "pharos":
            async with PharosAgent() as pharos:
                return await pharos.collect(target_symbol=gene_symbol)
        if source == "depmap":
            return await DepMapAgent().collect(target_symbol=gene_symbol)
        async with PubMedAgent(disease_term=disease_term) as pubmed:
            return await pubmed.collect(target_symbol=gene_symbol)

    async def run(source: SourceName) -> None:
        label = LABELS[source]
        started = time.perf_counter()
        evidence: EvidenceItem | None = None
        status: Literal["ok", "failed", "skipped"] = "failed"
        message = ""

        if source == "open_targets" and not resolution.ensembl_id:
            status = "skipped"
            message = "Open Targets skipped — Ensembl ID could not be resolved"
            bundle.errors.append(message)
        else:
            try:
                evidence = await fetch(source)
            except Exception as e:
                logger.error(f"[collect_node] {label} failed: {e}")
                message = f"{label} error: {e}"
                bundle.errors.append(message)
            else:
                if evidence is not None:
                    status = "ok"
                elif getattr(bundle, SLOTS[source]) is not None:
                    # A retry that comes back empty must not erase or contradict earlier data.
                    message = f"{label} returned no data on retry; keeping the earlier result"
                else:
                    message = f"{label} returned no data"
                    bundle.errors.append(message)

        if evidence is not None:
            setattr(bundle, SLOTS[source], evidence)
        events.emit(
            config,
            "source_result",
            {
                "source": source,
                "status": status,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "message": message,
            },
        )

    _drop_errors_for(bundle, sources)
    await asyncio.gather(*(run(s) for s in sources))


async def collect_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node: query evidence sources in parallel and merge the results into the bundle.

    Round 1 queries state["plan"]; a retry round queries state["reflection"]["sources"]. The
    bundle from earlier rounds is kept, and a source that returns nothing never erases evidence
    already collected. The bundle is always returned even if some evidence is missing.
    """
    resolution = state["resolution"]
    gene_symbol = state["gene_symbol"]
    round_ = state.get("round", 0) + 1

    existing = state.get("bundle")
    if existing is None:
        bundle = EvidenceBundle(
            target_symbol=gene_symbol,
            target_ensembl_id=resolution.ensembl_id,
            status=PipelineStatus.COLLECTING,
            # Warnings raised earlier (e.g. the resolver was unreachable) belong on the bundle.
            errors=list(state.get("errors", [])),
        )
    else:
        bundle = existing
        bundle.status = PipelineStatus.COLLECTING
    # "found" | "not_found" (the resolver answered: no such gene) | "unavailable" (it did not).
    bundle.metadata = {
        **(bundle.metadata or {}),
        "resolution": state.get("resolution_status", "found"),
    }

    if round_ == 1:
        wanted = set(state.get("plan", SOURCE_NAMES))
    else:
        wanted = set(state.get("reflection", {}).get("sources", []))
    sources: list[SourceName] = [s for s in SOURCE_NAMES if s in wanted]

    logger.info(f"[collect_node] {gene_symbol} round {round_}: querying {sources}")
    with events.step(config, "collect", round_) as info:
        if round_ == 1:
            for name in SOURCE_NAMES:
                if name not in sources:
                    events.emit(
                        config,
                        "source_result",
                        {"source": name, "status": "skipped", "duration_ms": 0,
                         "message": "not chosen by the planner"},
                    )
        await _collect_sources(bundle, resolution, state, sources, config)
        queried = {*(bundle.metadata or {}).get("sources_queried", []), *sources}
        bundle.metadata = {
            **(bundle.metadata or {}),
            "sources_queried": [s for s in SOURCE_NAMES if s in queried],
        }
        info["summary"] = f"{bundle.n_sources()}/{len(SOURCE_NAMES)} sources returned data"

    logger.info(f"[collect_node] {gene_symbol}: {bundle.n_sources()}/4 agents returned data")
    return {"bundle": bundle, "round": round_}


def score_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node: compute aggregate_score from collected evidence (synchronous; no I/O).
    Runs again after every retry round, from the merged evidence.
    """
    bundle = state["bundle"]
    logger.info(f"[score_node] Scoring {bundle.target_symbol}")

    with events.step(config, "score", state.get("round", 1)) as info:
        bundle = ScoringAgent().score(bundle)
        info["summary"] = (
            f"aggregate score {bundle.aggregate_score:.3f}"
            if bundle.aggregate_score is not None
            else "not scored"
        )

    return {"bundle": bundle}


def route_after_resolve(state: PipelineState) -> Literal["plan", "stop"]:
    """Stop right away when the gene definitively does not exist (and the caller wants that)."""
    if state.get("raise_not_found") and state.get("resolution_status") == "not_found":
        return "stop"
    return "plan"


def route_after_reflect(state: PipelineState) -> Literal["collect", "explain"]:
    """Conditional edge: retry goes back to collect, anything else on to explain."""
    reflection = state.get("reflection", {})
    # Belt and braces: the cap is enforced in reflect_node, and again here.
    if reflection.get("action") == "retry" and state.get("round", 1) <= MAX_EXTRA_ROUNDS:
        return "collect"
    return "explain"


async def explain_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Node: build the explanation. The deterministic explanation is always built first. With the
    LLM on, its assessment and supporting facts replace the template text only if every number
    in them is grounded in the evidence; otherwise the deterministic text stands.
    """
    bundle = state["bundle"]
    logger.info(f"[explain_node] Explaining {bundle.target_symbol}")
    fallbacks: list[str] = list(state.get("fallbacks", []))
    use_llm = bool(state.get("use_llm"))
    explanation_source = "deterministic"

    with events.step(config, "explain", state.get("round", 1)) as info:
        bundle = ExplanationAgent().explain(bundle)
        client = events.get_llm(config)
        if use_llm and client is not None and bundle.explanation is not None:
            result, problem = await llm_explain(client, bundle)
            if result is not None:
                bundle.explanation.overall_assessment = result.overall_assessment
                if result.supporting_evidence:
                    bundle.explanation.supporting_evidence = result.supporting_evidence
                explanation_source = "llm"
            else:
                fallbacks.append(f"explain: {problem}")
        elif use_llm:
            fallbacks.append("explain: no LLM available")

        bundle.completed_at = datetime.now(UTC)
        if use_llm:
            bundle.metadata = {
                **(bundle.metadata or {}),
                "agent": {
                    "llm": {"provider": client.provider, "model": client.model} if client else None,
                    "plan": state.get("plan", list(SOURCE_NAMES)),
                    "plan_reason": state.get("plan_reason", ""),
                    "rounds": state.get("round", 1),
                    "reflection": state.get("reflection", {}),
                    "explanation_source": explanation_source,
                    "fallbacks": fallbacks,
                },
            }
        info["summary"] = f"tier {bundle.tier()} ({explanation_source} explanation)"

    return {"bundle": bundle, "fallbacks": fallbacks}


def build_pipeline() -> Any:
    """
    Construct and compile the LangGraph pipeline.
    Returns a compiled graph ready to invoke.
    """
    graph = StateGraph(PipelineState)

    graph.add_node("resolve", resolve_node)
    graph.add_node("plan",    plan_node)
    graph.add_node("collect", collect_node)
    graph.add_node("score",   score_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("explain", explain_node)

    graph.set_entry_point("resolve")
    graph.add_conditional_edges("resolve", route_after_resolve, {"plan": "plan", "stop": END})
    graph.add_edge("plan",    "collect")
    graph.add_edge("collect", "score")
    graph.add_edge("score",   "reflect")
    graph.add_conditional_edges(
        "reflect", route_after_reflect, {"collect": "collect", "explain": "explain"}
    )
    graph.add_edge("explain", END)

    return graph.compile()


class Orchestrator:
    """
    LangGraph-based orchestrator for the Agent4Target pipeline.

        resolve -> plan -> collect -> score -> reflect -> (collect again | explain)

    Usage:
        orch = Orchestrator()
        bundle = await orch.run("BRCA1")                          # deterministic
        bundle = await orch.run("BRCA1", use_llm=True, llm=client)  # planner + reflect loop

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
        enable_tracing()

    async def run(
        self,
        gene_symbol: str,
        emit: Emit | None = None,
        *,
        use_llm: bool = False,
        llm: LLM | None = None,
        data_mode: str | None = None,
        raise_not_found: bool = True,
    ) -> EvidenceBundle:
        """
        Run the full pipeline for one gene.

        Args:
            gene_symbol: e.g. "BRCA1"
            emit:        optional progress callback, emit(event_name, data)
            use_llm:     let the LLM plan sources and review evidence. If no usable `llm` is
                         given (or its calls fail) the deterministic behaviour is used instead.
            llm:         the LLM client (see agent4target.llm.get_llm)
            data_mode:   "live" or "fixtures" (default: $DATA_MODE, else live). In fixtures mode
                         recorded evidence is served and no network is used.
            raise_not_found: raise GeneNotFoundError when the resolver answers and finds no gene
                         with this exact symbol (no source is queried). False keeps the
                         original behaviour: warn, skip Open Targets, score what is left. A
                         resolver that cannot be reached is never "not found": it is a warning.

        Returns:
            Fully populated EvidenceBundle.
            Source failures never raise; they are reported in bundle.errors.

        Raises:
            InvalidInputError: the symbol is malformed (see agent4target.symbols).
            NoFixtureError:    fixtures mode and no recorded fixture for this gene.
            GeneNotFoundError: the resolver definitively found no such gene (raise_not_found).
        """
        gene_symbol = normalize_gene(gene_symbol)
        mode = resolve_data_mode(data_mode)
        if mode == "fixtures" and not has_fixture(gene_symbol):
            raise NoFixtureError(gene_symbol)
        logger.info(f"[Orchestrator] ══ Starting pipeline for {gene_symbol} ══")

        initial_state: PipelineState = {
            "gene_symbol":  gene_symbol,
            "disease_id":   self.disease_id,
            "disease_term": self.disease_term,
            "use_llm":      use_llm,
            "data_mode":    mode,
            "raise_not_found": raise_not_found,
            "errors":       [],
            "fallbacks":    [],
        }

        try:
            final_state = await self.pipeline.ainvoke(
                initial_state, config={"configurable": {"emit": emit, "llm": llm}}
            )
        except Exception as e:
            logger.error(f"[Orchestrator] Pipeline failed for {gene_symbol}: {e}")
            # Return a failed bundle rather than raising
            return EvidenceBundle(
                target_symbol=gene_symbol,
                status=PipelineStatus.FAILED,
                errors=[f"Pipeline error: {e}"],
                completed_at=datetime.now(UTC),
            )

        if raise_not_found and final_state.get("resolution_status") == "not_found":
            raise GeneNotFoundError(gene_symbol, next(iter(final_state.get("errors") or []), None))

        bundle: EvidenceBundle = final_state["bundle"]
        logger.info(
            f"[Orchestrator] ══ {gene_symbol} complete: "
            f"score={bundle.aggregate_score:.3f}, "
            f"confidence="
            f"{bundle.explanation.confidence_level.value if bundle.explanation else 'N/A'}"
            f" ══"
        )
        return bundle

    def print_graph(self) -> None:
        """Print the pipeline DAG as a Mermaid diagram."""
        print(self.pipeline.get_graph().draw_mermaid())
