"""plan_node: the LLM decides which evidence sources to query for this gene."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from . import events
from .sources import DESCRIPTIONS, SOURCE_NAMES, SourceName
from .state import PipelineState

logger = logging.getLogger(__name__)

PLAN_SYSTEM = """You plan evidence collection for a therapeutic-target scoring pipeline.
Given a gene and an optional disease, choose which sources to query. Each query costs time, so
skip a source only when it is very unlikely to return anything useful for this gene. For
example, a poorly characterised ("dark") gene has no CRISPR dependency data, so DepMap can be
skipped; a known drug target should get every source. Never choose zero sources.
Reply with JSON: {"sources": [...], "reason": "<one sentence>"} using only the source names
provided."""


class PlanDecision(BaseModel):
    sources: list[SourceName]
    reason: str


def _fallback(reason: str) -> tuple[list[str], str]:
    return list(SOURCE_NAMES), reason


async def plan_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    """
    Output: state["plan"] (sources to query, in canonical order), state["plan_reason"].

    With use_llm off this is a silent pass-through that plans every source. With use_llm on but
    no usable LLM (not configured, timed out, bad output) it plans every source too and records
    the fallback, so the pipeline always continues.
    """
    if not state.get("use_llm"):
        return {"plan": list(SOURCE_NAMES), "plan_reason": ""}

    fallbacks: list[str] = list(state.get("fallbacks", []))
    with events.step(config, "plan") as info:
        client = events.get_llm(config)
        decision: PlanDecision | None = None
        if client is None:
            fallbacks.append("plan: no LLM available")
        else:
            payload = {
                "task": "plan",
                "gene": state["gene_symbol"],
                "disease": state.get("disease_term") or "cancer",
                "sources": {name: DESCRIPTIONS[name] for name in SOURCE_NAMES},
            }
            decision = await events.ask(
                client,
                PlanDecision,
                [SystemMessage(PLAN_SYSTEM), HumanMessage(json.dumps(payload))],
                label="plan",
            )
            if decision is None:
                fallbacks.append("plan: LLM call failed")

        chosen: list[str] = [s for s in SOURCE_NAMES if decision and s in decision.sources]
        plan: list[str]
        if decision is not None and chosen:
            plan, reason = chosen, decision.reason
        else:
            if decision is not None:
                fallbacks.append("plan: LLM chose no sources")
            plan, reason = _fallback("LLM planning unavailable; querying every source")

        events.emit(config, "plan", {"sources": plan, "reason": reason})
        info["summary"] = f"{len(plan)} of {len(SOURCE_NAMES)} sources"

    return {"plan": plan, "plan_reason": reason, "fallbacks": fallbacks}
