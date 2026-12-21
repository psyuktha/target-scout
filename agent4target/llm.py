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
    LLM_RATE_LIMIT_RETRIES, LLM_RATE_LIMIT_BACKOFF_S  retries for 429 (rate limited) and 503
                   (overloaded) responses

Real providers are built with LangChain's `init_chat_model`, so changing provider is a config
change. `MockLLM` is a scripted offline stand-in used when LLM_PROVIDER=mock.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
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
    # 429 (rate limited) and 503 (overloaded) are retried separately and more patiently: free tiers limit per minute.
    rate_limit_retries: int = 5
    rate_limit_backoff_s: float = 2.0  # doubled after every 429, capped at rate_limit_max_s
    rate_limit_max_s: float = 60.0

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
            rate_limit_retries=max(0, int(number("LLM_RATE_LIMIT_RETRIES", 5))),
            rate_limit_backoff_s=max(0.0, number("LLM_RATE_LIMIT_BACKOFF_S", 2.0)),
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


_RETRY_HINT = re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def is_rate_limited(error: BaseException) -> bool:
    """True for an HTTP 429 / RESOURCE_EXHAUSTED error, however the SDK wraps it."""
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        for attr in ("code", "status_code", "status"):
            if getattr(err, attr, None) in (429, "429", "RESOURCE_EXHAUSTED"):
                return True
        text = str(err)
        if "429" in text or "RESOURCE_EXHAUSTED" in text or type(err).__name__ in {
            "ResourceExhausted", "RateLimitError", "TooManyRequests",
        }:
            return True
        err = err.__cause__ or err.__context__
    return False


def is_overloaded(error: BaseException) -> bool:
    """True for HTTP 503 / UNAVAILABLE ("high demand"): transient, worth the patient back-off."""
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if getattr(err, "code", None) == 503 or getattr(err, "status_code", None) == 503:
            return True
        text = str(err)
        if "503 UNAVAILABLE" in text or "status': 'UNAVAILABLE" in text:
            return True
        err = err.__cause__ or err.__context__
    return False


def retry_hint_s(error: BaseException) -> float:
    """The 'Please retry in 35.2s' hint Gemini puts in 429 messages, or 0."""
    match = _RETRY_HINT.search(str(error))
    return float(match.group(1)) if match else 0.0


def redact(text: str) -> str:
    """Hide the API key if an SDK error message happens to include it."""
    key = os.environ.get("GOOGLE_API_KEY", "")
    return text.replace(key, "***") if len(key) >= 8 else text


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
        cfg = self.settings
        failures = 0  # ordinary failures, capped at max_retries + 1 attempts
        limited = 0  # 429s, capped separately at rate_limit_retries
        while True:
            try:
                runnable = self.chat_model.with_structured_output(schema)
                raw = await asyncio.wait_for(
                    runnable.ainvoke(list(messages)), timeout=cfg.timeout_s
                )
                return raw if isinstance(raw, schema) else schema.model_validate(raw)
            except Exception as e:  # noqa: BLE001 - includes TimeoutError and validation errors
                if is_rate_limited(e) or is_overloaded(e):
                    limited += 1
                    if limited > cfg.rate_limit_retries:
                        logger.warning("[llm] %s: still rate limited after %d retries, giving up",
                                       label, cfg.rate_limit_retries)
                        return None
                    wait = min(
                        cfg.rate_limit_max_s,
                        max(cfg.rate_limit_backoff_s * 2 ** (limited - 1), retry_hint_s(e)),
                    )
                    logger.warning("[llm] %s rate limited (429), retry %d/%d in %.1fs",
                                   label, limited, cfg.rate_limit_retries, wait)
                    await asyncio.sleep(wait)
                    continue
                failures += 1
                attempts = cfg.max_retries + 1
                logger.warning(
                    "[llm] %s attempt %d/%d failed: %s: %s",
                    label, failures, attempts, type(e).__name__, redact(str(e)),
                )
                if failures >= attempts:
                    logger.warning("[llm] %s: giving up after %d attempts", label, attempts)
                    return None
                await asyncio.sleep(cfg.backoff_s * 2 ** (failures - 1))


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
            logger.warning("[llm] could not build %s model %r: %s", cfg.provider, cfg.model, redact(str(e)))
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
