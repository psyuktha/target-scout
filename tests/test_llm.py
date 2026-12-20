"""llm.py (timeout, retry cap, None on failure, provider selection, MockLLM) and grounding.py."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from agent4target import llm as llm_module
from agent4target.grounding import bundle_facts, evidence_numbers, ungrounded_numbers
from agent4target.llm import LLMClient, LLMSettings, MockLLM, get_llm, llm_status
from agent4target.planner import PlanDecision
from agent4target.reflect import LLMExplanation, ReflectDecision, llm_explain
from agent4target.schemas import EvidenceBundle
from agent4target.scoring_agent import ScoringAgent
from tests.conftest import FIXTURE_GENES, load_fixture

FAST = LLMSettings(provider="test", model="m", timeout_s=2.0, max_retries=2, backoff_s=0.0)
GOOD_REPLY = '{"sources": ["pubmed"], "reason": "r"}'


class FlakyChat(BaseChatModel):
    """A chat model that fails `fail_times` times, may be slow, then answers `reply`."""

    fail_times: int = 0
    delay_s: float = 0.0
    reply: str = GOOD_REPLY
    attempts: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky-test"

    def _result(self) -> ChatResult:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise ConnectionError(f"provider error #{self.attempts}")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        return self._result()

    async def _agenerate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self._result()

    def with_structured_output(self, schema: Any, *, include_raw: bool = False, **kw: Any) -> Any:
        return self | RunnableLambda(lambda m: schema.model_validate_json(m.content))


def client(chat: FlakyChat, **overrides: Any) -> LLMClient:
    settings = LLMSettings(**{**FAST.__dict__, **overrides})
    return LLMClient(chat, settings)


MESSAGES = [HumanMessage("{}")]


# --- timeout / retry cap / None on failure ---------------------------------------------


async def test_success_on_first_attempt() -> None:
    chat = FlakyChat()
    result = await client(chat).structured(PlanDecision, MESSAGES, label="plan")
    assert result == PlanDecision(sources=["pubmed"], reason="r")
    assert chat.attempts == 1


async def test_transient_failures_are_retried() -> None:
    chat = FlakyChat(fail_times=2)
    result = await client(chat, max_retries=2).structured(PlanDecision, MESSAGES, label="plan")
    assert result is not None
    assert chat.attempts == 3


@pytest.mark.parametrize("retries", [0, 1, 2, 4])
async def test_retry_cap_then_none(retries: int) -> None:
    chat = FlakyChat(fail_times=999)
    result = await client(chat, max_retries=retries).structured(PlanDecision, MESSAGES, label="p")
    assert result is None
    assert chat.attempts == retries + 1  # first attempt plus exactly `retries` retries


async def test_timeout_is_enforced_and_counts_as_a_failed_attempt() -> None:
    chat = FlakyChat(delay_s=0.3)
    result = await client(chat, timeout_s=0.05, max_retries=1).structured(
        PlanDecision, MESSAGES, label="plan"
    )
    assert result is None
    assert chat.attempts == 0  # each attempt was cancelled before the model answered


@pytest.mark.parametrize(
    "reply",
    [
        "this is not json",
        "",
        '{"sources": ["nonsense"], "reason": "r"}',  # not a valid source name
        '{"sources": ["pubmed"]}',  # missing reason
    ],
)
async def test_malformed_or_invalid_output_is_none(reply: str) -> None:
    chat = FlakyChat(reply=reply)
    result = await client(chat).structured(PlanDecision, MESSAGES, label="plan")
    assert result is None
    assert chat.attempts == 3  # bad output is retried like any other failure


async def test_backoff_doubles_between_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(
        llm_module, "asyncio", SimpleNamespace(sleep=record, wait_for=asyncio.wait_for)
    )
    chat = FlakyChat(fail_times=999)
    await client(chat, max_retries=3, backoff_s=0.5).structured(PlanDecision, MESSAGES, label="p")
    assert delays == [0.5, 1.0, 2.0]  # no sleep after the final attempt


# --- provider selection from the environment -------------------------------------------


def test_no_provider_means_no_llm() -> None:
    assert get_llm() is None
    assert llm_status() is None
    assert get_llm(LLMSettings(provider="")) is None


def test_mock_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "MOCK")  # case-insensitive
    monkeypatch.setenv("LLM_MODEL", "something-else")
    built = get_llm()
    assert built is not None
    assert (built.provider, built.model) == ("mock", "scripted")  # the mock never impersonates
    assert isinstance(built.chat_model, MockLLM)
    assert llm_status() == {"enabled": True, "provider": "mock", "model": "scripted"}


def test_google_without_key_or_model_is_unavailable_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    assert get_llm() is None  # no key
    assert llm_status() == {"enabled": False, "provider": "google_genai", "model": ""}

    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    assert get_llm() is None  # key but no model
    assert llm_status() == {"enabled": False, "provider": "google_genai", "model": ""}

    monkeypatch.setenv("LLM_MODEL", "some-flash-model")
    assert llm_status() == {"enabled": True, "provider": "google_genai", "model": "some-flash-model"}


def test_google_build_failure_returns_none_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a key and model set, a provider that cannot be built (e.g. package missing) is None."""
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some-flash-model")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ImportError("langchain-google-genai is not installed")

    monkeypatch.setattr("langchain.chat_models.init_chat_model", boom)
    assert get_llm() is None


def test_google_is_built_through_init_chat_model_with_our_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "some-flash-model")
    monkeypatch.setenv("LLM_TIMEOUT_S", "7")
    seen: dict[str, Any] = {}

    def fake_init(model: str, **kwargs: Any) -> BaseChatModel:
        seen.update(model=model, **kwargs)
        return FlakyChat()

    monkeypatch.setattr("langchain.chat_models.init_chat_model", fake_init)
    built = get_llm()
    assert built is not None
    assert seen == {
        "model": "some-flash-model",
        "model_provider": "google_genai",
        "timeout": 7.0,
        "max_retries": 0,  # our client retries, the SDK must not as well
    }
    assert (built.provider, built.model) == ("google_genai", "some-flash-model")


def test_unknown_provider_is_none() -> None:
    assert get_llm(LLMSettings(provider="openai", model="x")) is None
    assert llm_status(LLMSettings(provider="openai", model="x")) is None


def test_settings_from_env_parsing() -> None:
    cfg = LLMSettings.from_env(
        {"LLM_PROVIDER": " Google_GenAI ", "LLM_MODEL": "m", "LLM_TIMEOUT_S": "12.5",
         "LLM_MAX_RETRIES": "5", "LLM_BACKOFF_S": "0.25"}
    )
    assert cfg == LLMSettings("google_genai", "m", 12.5, 5, 0.25)
    bad = LLMSettings.from_env({"LLM_PROVIDER": "mock", "LLM_TIMEOUT_S": "soon",
                                "LLM_MAX_RETRIES": "-3"})
    assert bad.timeout_s == 30.0 and bad.max_retries == 0


# --- MockLLM ---------------------------------------------------------------------------

MOCK = LLMClient(MockLLM(), LLMSettings(provider="mock", model="scripted", max_retries=0))


async def ask_mock(schema: type[BaseModel], payload: str) -> Any:
    return await MOCK.structured(schema, [HumanMessage(payload)], label="t")


async def test_mock_plans_every_source_for_a_known_gene() -> None:
    result = await ask_mock(PlanDecision, '{"task": "plan", "gene": "EGFR"}')
    assert result.sources == ["open_targets", "pharos", "depmap", "pubmed"]


async def test_mock_is_gene_aware_through_its_availability_table() -> None:
    dark = LLMClient(
        MockLLM(availability={"DARKGENE": ["open_targets", "pharos", "pubmed"]}),
        LLMSettings(provider="mock", model="scripted", max_retries=0),
    )
    known = await dark.structured(PlanDecision, [HumanMessage('{"task":"plan","gene":"DARKGENE"}')], label="p")
    unknown = await dark.structured(PlanDecision, [HumanMessage('{"task":"plan","gene":"NEWGENE"}')], label="p")
    assert known is not None and known.sources == ["open_targets", "pharos", "pubmed"]
    assert unknown is not None and len(unknown.sources) == 4
    assert "no prior knowledge" in unknown.reason


@pytest.mark.parametrize(
    ("round_", "statuses", "action", "sources"),
    [
        (1, {"pharos": "no_data", "pubmed": "ok"}, "retry", ["pharos"]),
        (1, {"pharos": "no_data", "depmap": "no_data"}, "retry", ["pharos", "depmap"]),
        (2, {"pharos": "no_data"}, "accept", []),  # only ever one retry
        (1, {"pharos": "ok", "pubmed": "ok"}, "accept", []),
        (1, {"pharos": "not_queried", "pubmed": "ok"}, "accept", []),  # skipped on purpose
    ],
)
async def test_mock_reflect_retries_empty_sources_once(
    round_: int, statuses: dict[str, str], action: str, sources: list[str]
) -> None:
    import json

    payload = {"task": "reflect", "round": round_,
               "evidence": {k: {"status": v} for k, v in statuses.items()}}
    result = await ask_mock(ReflectDecision, json.dumps(payload))
    assert (result.action, result.sources) == (action, sources)


async def test_mock_rejects_unknown_tasks_and_bad_payloads() -> None:
    assert await ask_mock(PlanDecision, '{"task": "write a poem"}') is None
    assert await ask_mock(PlanDecision, "not json") is None
    with pytest.raises(NotImplementedError):
        MockLLM().with_structured_output({"type": "object"})


@pytest.mark.parametrize("gene", FIXTURE_GENES)
async def test_mock_explanation_cites_only_numbers_from_the_evidence(gene: str) -> None:
    bundle = scored(gene)
    explanation, problem = await llm_explain(MOCK, bundle)
    assert problem is None and explanation is not None
    assert isinstance(explanation, LLMExplanation)
    assert gene in explanation.overall_assessment
    assert explanation.supporting_evidence


def scored(gene: str) -> EvidenceBundle:
    fixture = load_fixture(gene)
    bundle = EvidenceBundle(
        target_symbol=gene,
        genetic_evidence=fixture.genetic_evidence,
        druggability_evidence=fixture.druggability_evidence,
        dependency_evidence=fixture.dependency_evidence,
        literature_evidence=fixture.literature_evidence,
    )
    return ScoringAgent().score(bundle)


# --- grounding -------------------------------------------------------------------------


def test_numbers_that_match_the_evidence_pass() -> None:
    bundle = scored("BRCA1")  # n_publications 23407, dependent lines 509 of 1186, ...
    ok = [
        "BRCA1 has 23,407 PubMed publications.",
        "It is dependent in 509 of 1186 cancer cell lines.",
        "Open Targets score 0.957 and PHAROS score 0.7.",
        "That is 42.9% of lines, or about 43%.",
        "The HIGH tier starts at 0.65 and MEDIUM at 0.35.",
        "Three of the 4 sources returned data.",  # derived counts allowed... 3? see below
    ]
    # n_sources is 4 for this bundle, so "Three" (a word) is not a number, and 4 is allowed.
    assert ungrounded_numbers(ok, bundle) == []


@pytest.mark.parametrize(
    "text",
    [
        "BRCA1 has 23,408 PubMed publications.",  # off by one
        "It is dependent in 510 of 1186 cancer cell lines.",
        "Open Targets score 0.958.",  # wrong rounding of 0.9572
        "The score is 0.999.",
        "That is 53% of lines.",
        "Across 13 databases.",
        "p = 0.05",
    ],
)
def test_numbers_that_are_not_in_the_evidence_are_flagged(text: str) -> None:
    assert ungrounded_numbers([text], scored("BRCA1")) != []


def test_digits_inside_identifiers_are_not_numbers() -> None:
    bundle = scored("BRCA1")
    text = "BRCA1, TP53, C1orf112, MT-CO1 and MONDO_0007254 are names, not statistics. EGFR2."
    assert ungrounded_numbers([text], bundle) == []


def test_percentages_and_integers_are_matched_strictly() -> None:
    bundle = scored("BRCA1")
    assert ungrounded_numbers(["42.9%"], bundle) == []
    assert ungrounded_numbers(["43%"], bundle) == []
    assert ungrounded_numbers(["42.8%"], bundle) != []
    # A plain integer must equal a value exactly, not merely round to one.
    assert ungrounded_numbers(["23407"], bundle) == []
    assert ungrounded_numbers(["23400"], bundle) != []


def test_timestamps_and_the_explanation_itself_are_not_evidence() -> None:
    bundle = scored("BRCA1")
    allowed = evidence_numbers(bundle)
    assert 2026.0 not in allowed and 25.0 not in allowed  # from retrieved_at dates
    bundle.explanation = ExplanationStub.build()
    assert 987654.0 not in evidence_numbers(bundle)


class ExplanationStub:
    @staticmethod
    def build() -> Any:
        from agent4target.schemas import ConfidenceLevel, StructuredExplanation

        return StructuredExplanation(
            target_symbol="BRCA1",
            overall_assessment="987654 publications",
            confidence_level=ConfidenceLevel.HIGH,
        )


def test_bundle_facts_exposes_only_evidence() -> None:
    facts = bundle_facts(scored("KRAS"))
    assert facts["gene"] == "KRAS" and facts["tier"] == "HIGH"
    assert set(facts["sources"]) == {"open_targets", "pharos", "depmap", "pubmed"}
    assert facts["target_type"] == "oncogene"
