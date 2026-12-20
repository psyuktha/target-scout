"""The LLM-in-control graph: planner, reflect loop, round cap, explanation, and fallbacks.

Everything is offline. Most tests drive the graph with a ScriptedLLM (exact decisions); a few use
the real MockLLM through LLM_PROVIDER=mock to check the end-to-end demo path.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agent4target import service
from agent4target.agents.pharos import PharosAgent
from agent4target.grounding import ungrounded_numbers
from agent4target.orchestrator import Orchestrator, route_after_reflect
from agent4target.reflect import MAX_EXTRA_ROUNDS, ReflectDecision, decide
from agent4target.schemas import EvidenceBundle
from agent4target.sources import SOURCE_NAMES
from tests.conftest import FIXTURE_GENES, ScriptedLLM, load_fixture

MockMygene = Callable[[str, str | None], None]
PatchAgents = Callable[..., dict[str, list[Any]]]

ENSEMBL = {
    "BRCA1": "ENSG00000012048",
    "EGFR": "ENSG00000146648",
    "KRAS": "ENSG00000133703",
    "TP53": "ENSG00000141510",
}


@pytest.fixture(autouse=True)
def _resolver(mock_mygene: MockMygene) -> None:
    for gene, ensembl_id in ENSEMBL.items():
        mock_mygene(gene, ensembl_id)


class Recorder:
    """An emit callback that keeps every event."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, name: str, data: dict[str, Any]) -> None:
        self.events.append((name, data))

    def of(self, name: str) -> list[dict[str, Any]]:
        return [d for n, d in self.events if n == name]

    def steps(self, name: str, kind: str = "step_start") -> list[dict[str, Any]]:
        return [d for d in self.of(kind) if d["step"] == name]


def plan(*sources: str, reason: str = "scripted plan") -> dict[str, Any]:
    return {"sources": list(sources), "reason": reason}


ACCEPT = {"action": "accept", "reason": "evidence is as complete as it will get", "sources": []}


def retry(*sources: str, reason: str = "try again") -> dict[str, Any]:
    return {"action": "retry", "reason": reason, "sources": list(sources)}


async def run_llm(
    llm: ScriptedLLM | None, gene: str = "BRCA1", emit: Recorder | None = None
) -> EvidenceBundle:
    return await Orchestrator().run(gene, emit=emit, use_llm=True, llm=llm)


def agent_meta(bundle: EvidenceBundle) -> dict[str, Any]:
    assert bundle.metadata is not None
    meta: dict[str, Any] = bundle.metadata["agent"]
    return meta


# --- planner ---------------------------------------------------------------------------


async def test_planner_chooses_which_sources_run(patch_agents: PatchAgents) -> None:
    calls = patch_agents("BRCA1")
    llm = ScriptedLLM(
        plan=[plan("pubmed", "open_targets", "pharos", reason="dark gene: no CRISPR data")],
        reflect=[ACCEPT],
    )
    rec = Recorder()

    bundle = await run_llm(llm, emit=rec)

    # Only the chosen sources were queried; DepMap was never called.
    assert [len(calls[s]) for s in ("open_targets", "pharos", "pubmed")] == [1, 1, 1]
    assert calls["depmap"] == []
    assert bundle.dependency_evidence is None
    assert bundle.n_sources() == 3
    assert agent_meta(bundle)["plan"] == ["open_targets", "pharos", "pubmed"]  # canonical order

    # The plan event carries the sources and the planner's reason.
    assert rec.of("plan") == [
        {"sources": ["open_targets", "pharos", "pubmed"], "reason": "dark gene: no CRISPR data"}
    ]
    skipped = {d["source"]: d for d in rec.of("source_result") if d["status"] == "skipped"}
    assert skipped["depmap"]["message"] == "not chosen by the planner"

    # A skipped source is not a failure: no warning, no "unavailable" caveat, and the weights
    # are re-normalised over what was queried.
    assert not any("DepMap" in e for e in bundle.errors)
    assert bundle.metadata is not None
    assert "dependency_evidence" not in bundle.metadata["normalized_weights"]
    assert bundle.explanation is not None
    caveats = " ".join(bundle.explanation.caveats)
    assert "Not queried: DepMap" in caveats
    assert "data unavailable from DepMap" not in caveats


async def test_planner_is_given_the_gene_disease_and_source_menu(patch_agents: PatchAgents) -> None:
    patch_agents("KRAS")
    llm = ScriptedLLM(plan=[plan(*SOURCE_NAMES)], reflect=[ACCEPT])
    await Orchestrator(disease_term="melanoma").run("kras", use_llm=True, llm=llm)

    label, payload = llm.calls[0]
    assert label == "plan"
    assert payload["gene"] == "KRAS"
    assert payload["disease"] == "melanoma"
    assert set(payload["sources"]) == set(SOURCE_NAMES)


async def test_planner_reply_is_ordered_and_deduplicated(patch_agents: PatchAgents) -> None:
    calls = patch_agents("BRCA1")
    llm = ScriptedLLM(plan=[plan("pubmed", "pharos", "pubmed")], reflect=[ACCEPT])
    bundle = await run_llm(llm)
    assert agent_meta(bundle)["plan"] == ["pharos", "pubmed"]
    assert len(calls["pubmed"]) == 1


async def test_planner_choosing_nothing_falls_back_to_every_source(
    patch_agents: PatchAgents,
) -> None:
    calls = patch_agents("BRCA1")
    llm = ScriptedLLM(plan=[{"sources": [], "reason": "nothing needed"}], reflect=[ACCEPT])
    bundle = await run_llm(llm)
    assert all(len(calls[s]) == 1 for s in SOURCE_NAMES)
    assert "plan: LLM chose no sources" in agent_meta(bundle)["fallbacks"]


async def test_without_use_llm_the_llm_is_never_called_and_no_agent_events(
    patch_agents: PatchAgents,
) -> None:
    patch_agents("BRCA1")
    llm = ScriptedLLM(plan=[plan("pubmed")], reflect=[retry("pubmed")])
    rec = Recorder()

    bundle = await Orchestrator().run("BRCA1", emit=rec, use_llm=False, llm=llm)

    assert llm.calls == []
    assert bundle.n_sources() == 4
    assert rec.of("plan") == [] and rec.of("reflect") == []
    assert rec.steps("plan") == [] and rec.steps("reflect") == []
    assert bundle.metadata is not None and "agent" not in bundle.metadata


# --- reflect: retry once, then accept --------------------------------------------------


async def test_reflect_retries_once_then_accepts(patch_agents: PatchAgents) -> None:
    calls = patch_agents("BRCA1", fail_first={"pharos": 1})
    llm = ScriptedLLM(
        plan=[plan(*SOURCE_NAMES)],
        reflect=[retry("pharos", reason="PHAROS came back empty"), ACCEPT],
    )
    rec = Recorder()

    bundle = await run_llm(llm, emit=rec)

    # Round 2 queried only PHAROS and merged it into the earlier evidence.
    assert [len(calls[s]) for s in ("open_targets", "depmap", "pubmed")] == [1, 1, 1]
    assert len(calls["pharos"]) == 2
    assert bundle.is_complete()
    assert bundle.errors == []  # the round-1 "no data" warning was superseded
    assert agent_meta(bundle)["rounds"] == 2

    # Two reflect decisions, and the timeline shows a second collect/score group.
    assert [(d["action"], d["sources"]) for d in rec.of("reflect")] == [
        ("retry", ["pharos"]),
        ("accept", []),
    ]
    assert [d["round"] for d in rec.steps("collect")] == [1, 2]
    assert [d["round"] for d in rec.steps("score")] == [1, 2]
    assert [d["round"] for d in rec.steps("reflect")] == [1, 2]
    assert [d["source"] for d in rec.of("source_result")][-1] == "pharos"

    # The reflector is shown which source is missing, and how many rounds remain.
    first, second = (p for label, p in llm.calls if label == "reflect")
    assert first["evidence"]["pharos"]["status"] == "no_data"
    assert first["round"] == 1 and first["extra_rounds_left"] == MAX_EXTRA_ROUNDS
    assert second["evidence"]["pharos"]["status"] == "ok"
    assert second["round"] == 2 and second["extra_rounds_left"] == MAX_EXTRA_ROUNDS - 1


async def test_reflect_can_ask_for_a_source_the_planner_skipped(patch_agents: PatchAgents) -> None:
    calls = patch_agents("BRCA1")
    llm = ScriptedLLM(
        plan=[plan("open_targets", "pharos", "pubmed")],
        reflect=[retry("depmap", reason="need dependency data after all"), ACCEPT],
    )
    bundle = await run_llm(llm)
    assert len(calls["depmap"]) == 1
    assert bundle.dependency_evidence is not None
    assert agent_meta(bundle)["rounds"] == 2
    assert not any("Not queried" in c for c in (bundle.explanation.caveats if bundle.explanation else []))


async def test_a_retry_that_returns_nothing_keeps_earlier_evidence(
    patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_agents("BRCA1")
    evidence = load_fixture("BRCA1").druggability_evidence
    seen = {"n": 0}

    async def once_then_nothing(self: PharosAgent, target_symbol: str, **kwargs: Any) -> Any:
        seen["n"] += 1
        return evidence if seen["n"] == 1 else None

    monkeypatch.setattr(PharosAgent, "collect", once_then_nothing)
    llm = ScriptedLLM(plan=[plan(*SOURCE_NAMES)], reflect=[retry("pharos"), ACCEPT])
    rec = Recorder()

    bundle = await run_llm(llm, emit=rec)

    assert seen["n"] == 2
    assert bundle.druggability_evidence == evidence  # not erased
    assert "PHAROS" not in " ".join(bundle.errors)  # and no false "no data" warning
    last = rec.of("source_result")[-1]
    assert last["source"] == "pharos" and "keeping the earlier result" in last["message"]


# --- the retry cap ---------------------------------------------------------------------


async def test_the_cap_stops_a_reflector_that_always_retries(patch_agents: PatchAgents) -> None:
    calls = patch_agents("BRCA1", fail={"pubmed"})  # never succeeds, so retrying never helps
    llm = ScriptedLLM(plan=[plan(*SOURCE_NAMES)], reflect=[retry("pubmed", reason="again")])
    rec = Recorder()

    bundle = await run_llm(llm, emit=rec)

    assert MAX_EXTRA_ROUNDS == 2
    assert len(calls["pubmed"]) == 1 + MAX_EXTRA_ROUNDS  # first round + two extra, no more
    assert llm.count("reflect") == 1 + MAX_EXTRA_ROUNDS
    assert agent_meta(bundle)["rounds"] == 1 + MAX_EXTRA_ROUNDS
    assert [d["round"] for d in rec.steps("collect")] == [1, 2, 3]

    actions = [d["action"] for d in rec.of("reflect")]
    assert actions == ["retry", "retry", "accept"]
    final = agent_meta(bundle)["reflection"]
    assert final["action"] == "accept" and final["capped"] is True
    assert "retry cap" in final["reason"]
    assert bundle.status.value == "done"  # and the run still completed
    assert bundle.explanation is not None


def test_decide_enforces_the_cap_at_the_boundary() -> None:
    asks = ReflectDecision(action="retry", reason="more", sources=["pubmed"])
    # Round 1 and round 2 may still retry; round 3 (two extra rounds already used) may not.
    for round_ in (1, 2):
        assert decide(asks, round_=round_, has_ensembl_id=True)["action"] == "retry"
    capped = decide(asks, round_=3, has_ensembl_id=True)
    assert capped["action"] == "accept" and capped["capped"] is True
    assert decide(asks, round_=99, has_ensembl_id=True)["action"] == "accept"


def test_decide_edge_cases() -> None:
    fallback = decide(None, round_=1, has_ensembl_id=True)
    assert fallback["action"] == "accept" and fallback["fallback"] is True

    accept = decide(ReflectDecision(action="accept", reason="done"), round_=1, has_ensembl_id=True)
    assert accept["action"] == "accept" and accept["reason"] == "done" and not accept["fallback"]

    # "retry" with nothing to retry is an accept.
    empty = decide(ReflectDecision(action="retry", reason="?"), round_=1, has_ensembl_id=True)
    assert empty["action"] == "accept"

    # Open Targets cannot succeed without an Ensembl ID, so it is not retried.
    ot = ReflectDecision(action="retry", reason="r", sources=["open_targets", "pubmed"])
    assert decide(ot, round_=1, has_ensembl_id=False)["sources"] == ["pubmed"]
    only_ot = ReflectDecision(action="retry", reason="r", sources=["open_targets"])
    assert decide(only_ot, round_=1, has_ensembl_id=False)["action"] == "accept"


def test_router_sends_retry_back_to_collect_and_never_past_the_cap() -> None:
    retry_state: Any = {"reflection": {"action": "retry"}, "round": 1}
    assert route_after_reflect(retry_state) == "collect"
    assert route_after_reflect({"reflection": {"action": "accept"}, "round": 1}) == "explain"
    assert route_after_reflect({"round": 1}) == "explain"
    over_cap: Any = {"reflection": {"action": "retry"}, "round": MAX_EXTRA_ROUNDS + 1}
    assert route_after_reflect(over_cap) == "explain"


# --- the demo path: MockLLM through LLM_PROVIDER=mock ----------------------------------


async def test_mock_provider_retries_exactly_once_when_a_source_is_empty(
    patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    calls = patch_agents("EGFR", fail_first={"pharos": 1})
    rec = Recorder()

    bundle = await service.analyze_gene("EGFR", emit=rec)

    assert len(calls["pharos"]) == 2
    assert [(d["action"], d["sources"]) for d in rec.of("reflect")] == [
        ("retry", ["pharos"]),
        ("accept", []),
    ]
    assert rec.of("plan")[0]["sources"] == list(SOURCE_NAMES)
    meta = agent_meta(bundle)
    assert meta["llm"] == {"provider": "mock", "model": "scripted"}
    assert meta["rounds"] == 2 and bundle.is_complete()


async def test_mock_provider_gives_up_after_one_retry(
    patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    calls = patch_agents("EGFR", fail={"pharos"})
    rec = Recorder()

    bundle = await service.analyze_gene("EGFR", emit=rec)

    assert len(calls["pharos"]) == 2  # first round + the single retry the mock asks for
    assert [d["action"] for d in rec.of("reflect")] == ["retry", "accept"]
    assert bundle.druggability_evidence is None
    assert any("PHAROS returned no data" in e for e in bundle.errors)  # the warning remains
    assert bundle.aggregate_score is not None


async def test_mock_provider_accepts_straight_away_when_everything_has_data(
    patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    patch_agents("EGFR")
    rec = Recorder()
    bundle = await service.analyze_gene("EGFR", emit=rec)
    assert [d["action"] for d in rec.of("reflect")] == ["accept"]
    assert agent_meta(bundle)["rounds"] == 1


@pytest.mark.parametrize("gene", FIXTURE_GENES)
async def test_mock_explanation_is_used_and_passes_the_grounding_check(
    gene: str, patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    patch_agents(gene)

    bundle = await service.analyze_gene(gene)

    meta = agent_meta(bundle)
    assert meta["explanation_source"] == "llm"
    assert meta["fallbacks"] == []
    assert bundle.explanation is not None
    texts = [bundle.explanation.overall_assessment, *bundle.explanation.supporting_evidence]
    assert ungrounded_numbers(texts, bundle) == []
    assert "not a clinical recommendation" in bundle.explanation.overall_assessment
    assert f"{bundle.aggregate_score:.3f}" in bundle.explanation.overall_assessment
    # Caveats stay deterministic.
    assert bundle.explanation.score_rationale  # still populated from the template


# --- LLM explanation: grounded vs. ungrounded ------------------------------------------


async def test_grounded_llm_explanation_replaces_the_template_text(
    patch_agents: PatchAgents,
) -> None:
    patch_agents("BRCA1")
    baseline = await Orchestrator().run("BRCA1")
    llm = ScriptedLLM(
        plan=[plan(*SOURCE_NAMES)],
        reflect=[ACCEPT],
        explain=[
            {
                "overall_assessment": "BRCA1 appears well supported (Open Targets score 0.957).",
                "supporting_evidence": ["23,407 PubMed publications"],
            }
        ],
    )

    bundle = await run_llm(llm)

    assert bundle.explanation is not None and baseline.explanation is not None
    assert bundle.explanation.overall_assessment == (
        "BRCA1 appears well supported (Open Targets score 0.957)."
    )
    assert bundle.explanation.supporting_evidence == ["23,407 PubMed publications"]
    assert bundle.explanation.caveats == baseline.explanation.caveats
    assert bundle.explanation.score_rationale == baseline.explanation.score_rationale
    assert agent_meta(bundle)["explanation_source"] == "llm"


async def test_ungrounded_number_makes_the_run_keep_the_deterministic_explanation(
    patch_agents: PatchAgents,
) -> None:
    patch_agents("BRCA1")
    baseline = await Orchestrator().run("BRCA1")
    llm = ScriptedLLM(
        plan=[plan(*SOURCE_NAMES)],
        reflect=[ACCEPT],
        explain=[
            {
                "overall_assessment": "BRCA1 scores 0.999, an exceptional target.",
                "supporting_evidence": ["12,345 PubMed publications"],
            }
        ],
    )

    bundle = await run_llm(llm)

    assert bundle.explanation is not None and baseline.explanation is not None
    assert bundle.explanation.overall_assessment == baseline.explanation.overall_assessment
    assert bundle.explanation.supporting_evidence == baseline.explanation.supporting_evidence
    meta = agent_meta(bundle)
    assert meta["explanation_source"] == "deterministic"
    problem = next(f for f in meta["fallbacks"] if f.startswith("explain:"))
    assert "0.999" in problem and "12,345" in problem


async def test_blank_llm_assessment_is_rejected(patch_agents: PatchAgents) -> None:
    patch_agents("BRCA1")
    llm = ScriptedLLM(
        plan=[plan(*SOURCE_NAMES)],
        reflect=[ACCEPT],
        explain=[{"overall_assessment": "   ", "supporting_evidence": []}],
    )
    bundle = await run_llm(llm)
    assert agent_meta(bundle)["explanation_source"] == "deterministic"
    assert bundle.explanation is not None and bundle.explanation.overall_assessment.strip()


# --- LLM failure falls back, and the pipeline still finishes ---------------------------


async def test_every_llm_call_failing_falls_back_to_the_deterministic_pipeline(
    patch_agents: PatchAgents,
) -> None:
    patch_agents("BRCA1")
    baseline = await Orchestrator().run("BRCA1")
    rec = Recorder()

    bundle = await run_llm(ScriptedLLM(), emit=rec)  # no scripts: every call fails (None)

    # Same result as the --no-llm path.
    assert bundle.aggregate_score == baseline.aggregate_score
    assert bundle.tier() == baseline.tier()
    assert bundle.is_complete() and bundle.errors == []
    assert bundle.explanation is not None and baseline.explanation is not None
    assert bundle.explanation.overall_assessment == baseline.explanation.overall_assessment

    # The fallbacks are visible, not silent.
    meta = agent_meta(bundle)
    assert meta["explanation_source"] == "deterministic"
    assert meta["fallbacks"] == [
        "plan: LLM call failed",
        "reflect: LLM call failed",
        "explain: LLM call failed",
    ]
    assert rec.of("plan")[0]["sources"] == list(SOURCE_NAMES)
    assert rec.of("plan")[0]["reason"].startswith("LLM planning unavailable")
    reflect_event = rec.of("reflect")[0]
    assert reflect_event["action"] == "accept" and "unavailable" in reflect_event["reason"]
    assert meta["reflection"]["fallback"] is True


async def test_no_llm_configured_still_finishes(patch_agents: PatchAgents) -> None:
    patch_agents("BRCA1")
    bundle = await run_llm(None)  # use_llm requested, but there is no client at all
    assert bundle.is_complete() and bundle.explanation is not None
    meta = agent_meta(bundle)
    assert meta["llm"] is None
    assert meta["fallbacks"] == [
        "plan: no LLM available",
        "reflect: no LLM available",
        "explain: no LLM available",
    ]


async def test_service_with_no_provider_set_falls_back(patch_agents: PatchAgents) -> None:
    patch_agents("EGFR")  # LLM_PROVIDER is unset (conftest clears it)
    bundle = await service.analyze_gene("EGFR", use_llm=True)
    assert bundle.is_complete()
    assert agent_meta(bundle)["llm"] is None
    assert agent_meta(bundle)["explanation_source"] == "deterministic"


async def test_service_with_use_llm_false_ignores_the_configured_provider(
    patch_agents: PatchAgents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    patch_agents("EGFR")
    rec = Recorder()
    bundle = await service.analyze_gene("EGFR", use_llm=False, emit=rec)
    assert rec.of("plan") == [] and rec.of("reflect") == []
    assert bundle.metadata is not None and "agent" not in bundle.metadata


async def test_a_client_that_raises_is_treated_as_a_failure(patch_agents: PatchAgents) -> None:
    patch_agents("BRCA1")

    class Exploding:
        provider = "exploding"
        model = "x"

        async def structured(self, schema: Any, messages: Any, *, label: str) -> Any:
            raise RuntimeError("provider blew up")

    bundle = await Orchestrator().run("BRCA1", use_llm=True, llm=Exploding())
    assert bundle.is_complete()
    assert bundle.status.value == "done"  # not FAILED
    assert agent_meta(bundle)["fallbacks"] == [
        "plan: LLM call failed",
        "reflect: LLM call failed",
        "explain: LLM call failed",
    ]


async def test_failed_llm_does_not_hide_a_real_source_failure(patch_agents: PatchAgents) -> None:
    patch_agents("BRCA1", fail={"pharos"})
    bundle = await run_llm(ScriptedLLM())  # all LLM calls fail; reflect cannot retry
    assert bundle.druggability_evidence is None
    assert any("PHAROS returned no data" in e for e in bundle.errors)
    assert bundle.aggregate_score is not None


def test_the_graph_has_the_loop_and_the_conditional_edge() -> None:
    mermaid = Orchestrator().pipeline.get_graph().draw_mermaid()
    for node in ("resolve", "plan", "collect", "score", "reflect", "explain"):
        assert node in mermaid
    assert "reflect -.-> collect" in mermaid or "reflect -.-> collect;" in mermaid
