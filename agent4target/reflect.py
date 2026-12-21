"""reflect_node: the LLM reviews the evidence and accepts it or asks for another round.

Also holds the LLM-written explanation, which is only used if every number in it is grounded
in the evidence bundle (see grounding.py); otherwise the deterministic explanation stands.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from . import events
from .grounding import bundle_facts, ungrounded_numbers
from .llm import LLM
from .schemas import EvidenceBundle
from .sources import LABELS, SLOTS, SOURCE_NAMES, SourceName
from .state import PipelineState

logger = logging.getLogger(__name__)

# Collection rounds beyond the first. Guarantees the retry loop terminates.
MAX_EXTRA_ROUNDS = 2

REFLECT_SYSTEM = """You review evidence collected for a therapeutic-target scoring pipeline.
For each source you are told whether it returned data. Decide:
  {"action": "accept", "reason": "...", "sources": []}
  {"action": "retry", "reason": "...", "sources": ["pubmed"]}
Retry only sources that returned no data and are likely to succeed if asked again (e.g. a
transient failure). Do not retry sources that were deliberately not queried. If the evidence
is as complete as it is likely to get, accept. Use only the source names provided."""

EXPLAIN_SYSTEM = """You explain a therapeutic-target score to a researcher. Write
"overall_assessment" (2 sentences) and "supporting_evidence" (short facts, one per source).
Rules: cite only numbers that appear in the facts you are given, rounded no more than shown;
hedge every claim ("suggests", "may"); make no clinical or treatment recommendation.
Reply with JSON: {"overall_assessment": "...", "supporting_evidence": ["..."]}."""


class ReflectDecision(BaseModel):
    action: Literal["accept", "retry"]
    reason: str
    sources: list[SourceName] = Field(default_factory=list)


class LLMExplanation(BaseModel):
    overall_assessment: str
    supporting_evidence: list[str] = Field(default_factory=list)


def evidence_status(bundle: EvidenceBundle) -> dict[str, dict[str, Any]]:
    """Per source: ok / no_data / not_queried, with the score when there is one."""
    queried = set(bundle.metadata.get("sources_queried", SOURCE_NAMES)) if bundle.metadata else set(
        SOURCE_NAMES
    )
    out: dict[str, dict[str, Any]] = {}
    for name in SOURCE_NAMES:
        evidence = getattr(bundle, SLOTS[name])
        if evidence is not None:
            out[name] = {"status": "ok", "score": evidence.score}
        elif name in queried:
            out[name] = {"status": "no_data"}
        else:
            out[name] = {"status": "not_queried"}
    return out


def _accept(reason: str, *, fallback: bool = False, capped: bool = False) -> dict[str, Any]:
    return {"action": "accept", "reason": reason, "sources": [], "fallback": fallback,
            "capped": capped}


def decide(
    decision: ReflectDecision | None, *, round_: int, has_ensembl_id: bool
) -> dict[str, Any]:
    """Turn the LLM's answer into the decision the graph acts on, enforcing the round cap."""
    if decision is None:
        return _accept("LLM unavailable; accepting the evidence as collected", fallback=True)
    if decision.action == "accept":
        return _accept(decision.reason)

    if round_ - 1 >= MAX_EXTRA_ROUNDS:
        return _accept(
            f"{decision.reason} (retry cap of {MAX_EXTRA_ROUNDS} extra rounds reached; accepting)",
            capped=True,
        )
    sources = [s for s in SOURCE_NAMES if s in decision.sources]
    if not has_ensembl_id:
        sources = [s for s in sources if s != "open_targets"]  # cannot succeed without the ID
    if not sources:
        return _accept("no retryable sources requested; accepting")
    return {"action": "retry", "reason": decision.reason, "sources": sources,
            "fallback": False, "capped": False}


async def reflect_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Output: state["reflection"] = {action, reason, sources, fallback, capped}.

    action "retry" sends the graph back to collect for `sources`; "accept" moves on to explain.
    With use_llm off this silently accepts. At most MAX_EXTRA_ROUNDS retries are ever allowed,
    whatever the LLM says.
    """
    if not state.get("use_llm"):
        return {"reflection": _accept("")}

    bundle: EvidenceBundle = state["bundle"]
    round_ = int(state.get("round", 1))
    fallbacks: list[str] = list(state.get("fallbacks", []))
    resolution = state.get("resolution")
    has_ensembl_id = bool(resolution and resolution.ensembl_id)

    with events.step(config, "reflect", round_) as info:
        client = events.get_llm(config)
        decision: ReflectDecision | None = None
        if client is None:
            fallbacks.append("reflect: no LLM available")
        else:
            payload = {
                "task": "reflect",
                "gene": bundle.target_symbol,
                "round": round_,
                "extra_rounds_left": max(0, MAX_EXTRA_ROUNDS - (round_ - 1)),
                "plan": state.get("plan", list(SOURCE_NAMES)),
                "evidence": evidence_status(bundle),
                "aggregate_score": bundle.aggregate_score,
            }
            decision = await events.ask(
                client,
                ReflectDecision,
                [SystemMessage(REFLECT_SYSTEM), HumanMessage(json.dumps(payload))],
                label="reflect",
            )
            if decision is None:
                fallbacks.append("reflect: LLM call failed")

        reflection = decide(decision, round_=round_, has_ensembl_id=has_ensembl_id)
        events.emit(
            config,
            "reflect",
            {k: reflection[k] for k in ("action", "reason", "sources")},
        )
        info["summary"] = (
            f"retry {', '.join(LABELS[s] for s in reflection['sources'])}"
            if reflection["action"] == "retry"
            else "accept"
        )

    return {"reflection": reflection, "fallbacks": fallbacks}


async def llm_explain(
    client: LLM, bundle: EvidenceBundle
) -> tuple[LLMExplanation | None, str | None]:
    """
    Ask the LLM to explain a scored bundle. Returns (explanation, None) when it is usable, or
    (None, why_not) when the call failed or cited a number that is not in the evidence.
    """
    payload = {"task": "explain", "facts": bundle_facts(bundle)}
    result = await events.ask(
        client,
        LLMExplanation,
        [SystemMessage(EXPLAIN_SYSTEM), HumanMessage(json.dumps(payload))],
        label="explain",
    )
    if result is None:
        return None, "LLM call failed"
    if not result.overall_assessment.strip():
        return None, "LLM returned an empty assessment"
    bad = ungrounded_numbers([result.overall_assessment, *result.supporting_evidence], bundle)
    if bad:
        return None, f"ungrounded numbers in LLM text: {', '.join(bad)}"
    return result, None
