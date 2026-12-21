"""Shared fixtures. Everything here is offline: no network, no LLM, nothing written to results/."""

from __future__ import annotations

import os

# Entry points read .env; tests must never see a developer's keys or settings.
os.environ["AGENT4TARGET_SKIP_DOTENV"] = "1"

import hashlib
import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from agent4target.agents.depmap import DepMapAgent
from agent4target.agents.opentargets import OpenTargetsAgent
from agent4target.agents.pharos import PharosAgent
from agent4target.agents.pubmed import PubMedAgent
from agent4target.orchestrator import MYGENE_URL
from agent4target.schemas import EvidenceBundle

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = ROOT / "tests" / "fixtures"
RESULTS_DIR = ROOT / "results"

FIXTURE_GENES = ("BRCA1", "EGFR", "KRAS", "TP53")


def load_fixture(gene: str) -> EvidenceBundle:
    """Load a recorded evidence bundle (see tests/fixtures/README.md)."""
    path = FIXTURE_DIR / f"{gene.lower()}_evidence.json"
    return EvidenceBundle.model_validate_json(path.read_text())


# --------------------------------------------------------------------------------------
# Safety nets
# --------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything tries to open a real socket. respx mocks sit above this."""

    def blocked(self: socket.socket, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own LLM settings must never leak into tests."""
    for name in (
        "LLM_PROVIDER", "LLM_MODEL", "GOOGLE_API_KEY",
        "LLM_TIMEOUT_S", "LLM_MAX_RETRIES", "LLM_BACKOFF_S",
        "LLM_RATE_LIMIT_RETRIES", "LLM_RATE_LIMIT_BACKOFF_S",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry back-off would otherwise add seconds per failing test."""

    async def instant(_seconds: float) -> None:
        return None

    # base_agent only uses asyncio.sleep; swap the module reference so asyncio itself is untouched.
    monkeypatch.setattr("agent4target.base_agent.asyncio", SimpleNamespace(sleep=instant))


def _snapshot(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="session", autouse=True)
def _results_dir_untouched() -> Iterator[None]:
    """The whole test session must leave results/ exactly as it found it."""
    before = _snapshot(RESULTS_DIR)
    yield
    assert _snapshot(RESULTS_DIR) == before, "tests modified files in results/"


# --------------------------------------------------------------------------------------
# Data fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture(params=FIXTURE_GENES)
def fixture_bundle(request: pytest.FixtureRequest) -> EvidenceBundle:
    return load_fixture(request.param)


@pytest.fixture
def mock_mygene() -> Iterator[Callable[[str, str | None], None]]:
    """
    Mock the MyGene.info resolver. Call mock(gene, ensembl_id); ensembl_id=None means
    "no such gene" (empty hits).
    """
    with respx.mock(assert_all_called=False) as router:

        def mock(gene: str, ensembl_id: str | None) -> None:
            hits: list[dict[str, Any]] = (
                [{"symbol": gene, "ensembl": {"gene": ensembl_id}, "entrezgene": "672"}]
                if ensembl_id
                else []
            )
            router.get(MYGENE_URL, params__contains={"q": gene}).mock(
                return_value=httpx.Response(200, json={"hits": hits})
            )

        yield mock


@pytest.fixture
def patch_agents(monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, list[Any]]]:
    """
    Replace each agent's collect() with a stub that returns the recorded fixture evidence for
    `gene`. Sources in `fail` always return None; `fail_first={"pharos": 1}` returns None for
    that many calls and the evidence afterwards. Returns a call log per agent.

        calls = patch_agents("BRCA1", fail={"pharos"})
    """

    def apply(
        gene: str, fail: set[str] | None = None, fail_first: dict[str, int] | None = None
    ) -> dict[str, list[Any]]:
        fixture = load_fixture(gene)
        failing = fail or set()
        initial_failures = dict(fail_first or {})
        calls: dict[str, list[Any]] = {"open_targets": [], "pharos": [], "depmap": [], "pubmed": []}

        def stub(name: str, evidence: Any) -> Callable[..., Any]:
            async def collect(self: Any, target_symbol: str, **kwargs: Any) -> Any:
                calls[name].append({"agent": self, "symbol": target_symbol, **kwargs})
                if name in failing or len(calls[name]) <= initial_failures.get(name, 0):
                    return None
                return evidence

            return collect

        monkeypatch.setattr(OpenTargetsAgent, "collect", stub("open_targets", fixture.genetic_evidence))
        monkeypatch.setattr(PharosAgent, "collect", stub("pharos", fixture.druggability_evidence))
        monkeypatch.setattr(DepMapAgent, "collect", stub("depmap", fixture.dependency_evidence))
        monkeypatch.setattr(PubMedAgent, "collect", stub("pubmed", fixture.literature_evidence))
        return calls

    return apply


class ScriptedLLM:
    """
    A stand-in for the LLM client (agent4target.llm.LLM) that returns scripted answers.

    `scripts` maps a call label ("plan", "reflect", "explain") to a list of answers consumed in
    order; the last answer repeats once the list is used up. An answer is a pydantic model, a
    dict (validated against the requested schema) or None (the call "failed"). A label with no
    script always fails. Every call is recorded as (label, payload sent to the model).
    """

    provider = "scripted"
    model = "test"

    def __init__(self, **scripts: list[Any]) -> None:
        self._scripts = {label: list(items) for label, items in scripts.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def count(self, label: str) -> int:
        return sum(1 for name, _ in self.calls if name == label)

    async def structured(
        self, schema: type[Any], messages: Any, *, label: str
    ) -> Any:
        last: BaseMessage = messages[-1]
        assert isinstance(last.content, str)
        self.calls.append((label, json.loads(last.content)))
        script = self._scripts.get(label)
        if not script:
            return None
        item = script.pop(0) if len(script) > 1 else script[0]
        if item is None:
            return None
        if isinstance(item, BaseModel):
            return item
        return schema.model_validate(item)

