"""
LLM access for the planner / reflect / explanation steps.

Rules this module enforces for every LLM call:
  * a timeout and a retry cap (with exponential back-off, for rate-limited free tiers);
  * any failure (timeout, provider error, malformed output) yields None, never an exception, so
    callers always have a deterministic fallback and the pipeline finishes with no key set.

The provider is chosen by environment variables, never in code:
    LLM_PROVIDER   mock | google_genai   (unset or empty = no LLM)
    LLM_MODEL      model name (mock ignores it)
    GOOGLE_API_KEY needed for google_genai
    LLM_TIMEOUT_S, LLM_MAX_RETRIES, LLM_BACKOFF_S   optional tuning

Real providers are built with LangChain's `init_chat_model`, so changing provider is a config
change. `MockLLM` is a scripted offline stand-in used when LLM_PROVIDER=mock.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

from .sources import SOURCE_NAMES

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PROVIDER_MOCK = "mock"
PROVIDER_GOOGLE = "google_genai"
MOCK_MODEL_NAME = "scripted"


@dataclass(frozen=True)
class LLMSettings:
    provider: str = ""
    model: str = ""
    timeout_s: float = 30.0
    max_retries: int = 2  # retries after the first attempt, so up to max_retries + 1 calls
    backoff_s: float = 1.0  # doubled after every failed attempt

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        source = os.environ if env is None else env

        def number(name: str, default: float) -> float:
            try:
                return float(source.get(name, default))
            except ValueError:
                logger.warning("[llm] ignoring non-numeric %s=%r", name, source.get(name))
                return default

        return cls(
            provider=source.get("LLM_PROVIDER", "").strip().lower(),
            model=source.get("LLM_MODEL", "").strip(),
            timeout_s=number("LLM_TIMEOUT_S", 30.0),
            max_retries=max(0, int(number("LLM_MAX_RETRIES", 2))),
            backoff_s=max(0.0, number("LLM_BACKOFF_S", 1.0)),
        )


class LLM(Protocol):
    """What the graph nodes need from an LLM. Tests substitute scripted implementations."""

    provider: str
    model: str

    async def structured(
        self, schema: type[T], messages: Sequence[BaseMessage], *, label: str
    ) -> T | None:
        """Ask for output matching `schema`. Returns None on any failure."""
        ...


class LLMClient:
    """A chat model plus the timeout / retry / None-on-failure policy."""

    def __init__(self, chat_model: BaseChatModel, settings: LLMSettings) -> None:
        self.chat_model = chat_model
        self.settings = settings
        self.provider = settings.provider
        self.model = settings.model

    async def structured(
        self, schema: type[T], messages: Sequence[BaseMessage], *, label: str
    ) -> T | None:
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            try:
                runnable = self.chat_model.with_structured_output(schema)
                raw = await asyncio.wait_for(
                    runnable.ainvoke(list(messages)), timeout=self.settings.timeout_s
                )
                return raw if isinstance(raw, schema) else schema.model_validate(raw)
            except Exception as e:  # noqa: BLE001 - includes TimeoutError and validation errors
                logger.warning(
                    "[llm] %s attempt %d/%d failed: %s: %s",
                    label, attempt + 1, attempts, type(e).__name__, e,
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self.settings.backoff_s * 2**attempt)
        logger.warning("[llm] %s: giving up after %d attempts", label, attempts)
        return None


# --------------------------------------------------------------------------------------
# MockLLM: scripted, offline, gene-aware
# --------------------------------------------------------------------------------------

# Sources the mock "knows" have data for a gene. Genes not listed get every source. Override
# per instance (MockLLM(availability=...)) to simulate e.g. a dark gene with no DepMap data.
DEFAULT_AVAILABILITY: dict[str, list[str]] = {
    "BRCA1": list(SOURCE_NAMES),
    "EGFR": list(SOURCE_NAMES),
    "KRAS": list(SOURCE_NAMES),
    "TP53": list(SOURCE_NAMES),
}


class MockLLM(BaseChatModel):
    """
    A deterministic stand-in for a chat model. Requests carry a JSON payload with a "task":

      plan     -> plan every source that has data for the gene
      reflect  -> if a chosen source came back empty on the first round, ask for exactly one
                  retry of those sources; otherwise accept
      explain  -> a short hedged explanation built only from numbers present in the payload

    Anything else (or a malformed payload) raises, which the client turns into None.
    """

    availability: dict[str, list[str]] = Field(default_factory=lambda: dict(DEFAULT_AVAILABILITY))

    @property
    def _llm_type(self) -> str:
        return "mock-scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = messages[-1].content
        if not isinstance(content, str):
            raise ValueError("MockLLM expects a JSON string payload")
        payload = json.loads(content)
        task = payload.get("task")
        handlers = {"plan": self._plan, "reflect": self._reflect, "explain": self._explain}
        if task not in handlers:
            raise ValueError(f"MockLLM cannot handle task {task!r}")
        reply = handlers[task](payload)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(reply)))])

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[Any, dict[str, Any] | BaseModel]:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise NotImplementedError("MockLLM only supports pydantic schemas")
        model: type[BaseModel] = schema

        def parse(message: Any) -> BaseModel:
            return model.model_validate_json(message.content)

        return self | RunnableLambda(parse)

    # --- task handlers ------------------------------------------------------------

    def _plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        gene = str(payload.get("gene", ""))
        known = self.availability.get(gene)
        sources = [s for s in SOURCE_NAMES if known is None or s in known]
        return {
            "sources": sources,
            "reason": (
                f"{gene}: querying {len(sources)} source(s) expected to have data"
                if known is not None
                else f"{gene}: no prior knowledge, querying all sources"
            ),
        }

    def _reflect(self, payload: dict[str, Any]) -> dict[str, Any]:
        evidence: dict[str, dict[str, Any]] = payload.get("evidence", {})
        empty = [s for s, e in evidence.items() if e.get("status") == "no_data"]
        if empty and int(payload.get("round", 1)) == 1:
            return {
                "action": "retry",
                "sources": empty,
                "reason": f"{', '.join(empty)} returned nothing on the first round; retrying once",
            }
        if empty:
            return {
                "action": "accept",
                "sources": [],
                "reason": f"{', '.join(empty)} still empty after a retry; accepting partial evidence",
            }
        return {"action": "accept", "sources": [], "reason": "all chosen sources returned data"}

    def _explain(self, payload: dict[str, Any]) -> dict[str, Any]:
        facts: dict[str, Any] = payload["facts"]
        gene = facts["gene"]
        tier = str(facts.get("tier") or "").upper()
        score = facts.get("aggregate_score")
        if score is None:
            return {"overall_assessment": f"{gene} could not be scored from the available data.",
                    "supporting_evidence": []}
        stance = {
            "HIGH": "the evidence suggests it is a promising candidate for further investigation",
            "MEDIUM": "the evidence suggests moderate support that needs further validation",
        }.get(tier, "the evidence suggests only limited support")
        overall = (
            f"{gene} has an aggregate score of {score:.3f} ({tier} tier); {stance}. "
            "This is a computational prioritisation, not a clinical recommendation."
        )
        lines: list[str] = []
        sources: dict[str, dict[str, Any]] = facts.get("sources", {})
        if (ot := sources.get("open_targets")) and ot.get("top_disease"):
            lines.append(
                f"Open Targets links it to {ot['top_disease']} "
                f"(association score {ot['top_disease_score']:.3f})"
            )
        if (ph := sources.get("pharos")) and ph.get("development_level"):
            lines.append(
                f"PHAROS development level {ph['development_level']} "
                f"with {ph['n_drugs']} known drugs"
            )
        if (dm := sources.get("depmap")) and dm.get("n_total_lines"):
            lines.append(
                f"DepMap: dependent in {dm['n_dependent_lines']} of {dm['n_total_lines']} "
                f"cancer cell lines ({dm['dependency_fraction'] * 100:.1f}%)"
            )
        if (pm := sources.get("pubmed")) and pm.get("n_publications") is not None:
            lines.append(f"{pm['n_publications']:,} PubMed publications")
        return {"overall_assessment": overall, "supporting_evidence": lines}


# --------------------------------------------------------------------------------------
# Construction from environment
# --------------------------------------------------------------------------------------


def get_llm(settings: LLMSettings | None = None) -> LLMClient | None:
    """
    Build the configured client, or None when no LLM is configured or it cannot be built
    (unknown provider, missing key, missing package). Never raises.
    """
    cfg = settings or LLMSettings.from_env()
    if not cfg.provider:
        return None
    if cfg.provider == PROVIDER_MOCK:
        mock_cfg = LLMSettings(
            provider=PROVIDER_MOCK,
            model=MOCK_MODEL_NAME,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            backoff_s=cfg.backoff_s,
        )
        return LLMClient(MockLLM(), mock_cfg)
    if cfg.provider == PROVIDER_GOOGLE:
        if not os.environ.get("GOOGLE_API_KEY"):
            logger.warning("[llm] LLM_PROVIDER=google_genai but GOOGLE_API_KEY is not set")
            return None
        if not cfg.model:
            logger.warning("[llm] LLM_PROVIDER=google_genai but LLM_MODEL is not set")
            return None
        try:
            from langchain.chat_models import init_chat_model

            # Our client does the retrying, so the provider SDK must not retry as well.
            chat_model = init_chat_model(
                cfg.model, model_provider=cfg.provider, timeout=cfg.timeout_s, max_retries=0
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[llm] could not build %s model %r: %s", cfg.provider, cfg.model, e)
            return None
        return LLMClient(chat_model, cfg)
    logger.warning("[llm] unknown LLM_PROVIDER %r (expected mock or google_genai)", cfg.provider)
    return None


def llm_status(settings: LLMSettings | None = None) -> dict[str, Any] | None:
    """
    For /api/health: {"enabled", "provider", "model"}, or None when no LLM is configured.
    The mock reports itself plainly so it can never be mistaken for a live model.
    """
    cfg = settings or LLMSettings.from_env()
    if cfg.provider == PROVIDER_MOCK:
        return {"enabled": True, "provider": PROVIDER_MOCK, "model": MOCK_MODEL_NAME}
    if cfg.provider == PROVIDER_GOOGLE:
        enabled = bool(os.environ.get("GOOGLE_API_KEY")) and bool(cfg.model)
        return {"enabled": enabled, "provider": PROVIDER_GOOGLE, "model": cfg.model}
    return None
