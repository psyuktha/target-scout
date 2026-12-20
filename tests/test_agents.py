"""One mocked HTTP exchange per agent (respx), checking parsing, scoring and failure handling."""

from __future__ import annotations

import math
from pathlib import Path

import httpx
import pytest
import respx

from agent4target.agents.depmap import DEPMAP_SUMMARY_URL, DepMapAgent
from agent4target.agents.opentargets import OpenTargetsAgent
from agent4target.agents.pharos import PharosAgent
from agent4target.agents.pubmed import LOG_CEILING, OPENALEX_BASE_URL, PUBMED_BASE_URL, PubMedAgent
from agent4target.base_agent import BaseAgent
from agent4target.schemas import DevelopmentLevel, EvidenceItem

OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
PHAROS_URL = "https://pharos-api.ncats.io/graphql"
ESEARCH_URL = f"{PUBMED_BASE_URL}/entrez/eutils/esearch.fcgi"
OPENALEX_URL = f"{OPENALEX_BASE_URL}/works"


# --- Open Targets ----------------------------------------------------------------------


def ot_response(scores: list[float]) -> dict[str, object]:
    rows = [
        {
            "disease": {"id": f"MONDO_{i}", "name": f"disease {i}"},
            "score": s,
            "datatypeScores": [{"id": "genetic_association", "score": s}],
        }
        for i, s in enumerate(scores)
    ]
    return {"data": {"target": {"id": "ENSG1", "approvedSymbol": "BRCA1", "associatedDiseases": {"rows": rows}}}}


@respx.mock
async def test_opentargets_parses_and_adds_breadth_bonus() -> None:
    respx.post(OT_URL).mock(return_value=httpx.Response(200, json=ot_response([0.8, 0.5, 0.4])))
    async with OpenTargetsAgent(max_retries=2) as agent:
        evidence = await agent.collect("BRCA1", ensembl_id="ENSG1")
    assert evidence is not None
    assert evidence.top_disease_name == "disease 0"
    assert evidence.top_disease_score == 0.8
    assert evidence.n_diseases == 3
    bonus = min(0.15, math.log1p(3) / math.log1p(20) * 0.15)
    assert evidence.score == pytest.approx(0.8 + bonus)
    assert evidence.raw_value == 0.8
    assert evidence.metadata["symbol_verified"] == "BRCA1"


@respx.mock
async def test_opentargets_score_is_clamped_to_one() -> None:
    respx.post(OT_URL).mock(return_value=httpx.Response(200, json=ot_response([0.99] * 10)))
    async with OpenTargetsAgent() as agent:
        evidence = await agent.collect("BRCA1", ensembl_id="ENSG1")
    assert evidence is not None and evidence.score == 1.0


@respx.mock
async def test_opentargets_without_ensembl_id_makes_no_request() -> None:
    route = respx.post(OT_URL)
    async with OpenTargetsAgent() as agent:
        assert await agent.collect("BRCA1", ensembl_id="") is None
    assert route.call_count == 0


@respx.mock
@pytest.mark.parametrize(
    "payload",
    [
        {"data": {"target": None}},
        {"data": {"target": {"associatedDiseases": {"rows": []}}}},
    ],
)
async def test_opentargets_no_data_returns_none(payload: dict[str, object]) -> None:
    respx.post(OT_URL).mock(return_value=httpx.Response(200, json=payload))
    async with OpenTargetsAgent() as agent:
        assert await agent.collect("X", ensembl_id="ENSG1") is None


@respx.mock
@pytest.mark.parametrize("status", [400, 503])
async def test_opentargets_http_errors_return_none(status: int) -> None:
    respx.post(OT_URL).mock(return_value=httpx.Response(status))
    async with OpenTargetsAgent(max_retries=2) as agent:
        assert await agent.collect("X", ensembl_id="ENSG1") is None


# --- PHAROS ----------------------------------------------------------------------------


def pharos_response(tdl: str, drugs: int = 0, ligands: int = 5) -> dict[str, object]:
    return {
        "data": {
            "target": {
                "sym": "EGFR",
                "tdl": tdl,
                "name": "Epidermal growth factor receptor",
                "ligandCounts": [{"name": "ligand", "value": ligands}, {"name": "drug", "value": drugs}],
            }
        }
    }


@respx.mock
async def test_pharos_parses_level_and_counts() -> None:
    respx.post(PHAROS_URL).mock(return_value=httpx.Response(200, json=pharos_response("Tchem", drugs=1)))
    async with PharosAgent() as agent:
        evidence = await agent.collect("EGFR")
    assert evidence is not None
    assert evidence.development_level is DevelopmentLevel.TCHEM
    assert evidence.n_drugs == 1 and evidence.n_ligands == 5
    assert evidence.protein_name == "Epidermal growth factor receptor"
    assert evidence.score == pytest.approx(0.70 + 0.02)


@respx.mock
@pytest.mark.parametrize(
    ("tdl", "drugs", "expected"),
    [("Tclin", 26, 1.0), ("Tbio", 0, 0.40), ("Tdark", 0, 0.10), ("Tdark", 99, 0.18)],
)
async def test_pharos_level_base_scores_and_drug_bonus_cap(tdl: str, drugs: int, expected: float) -> None:
    respx.post(PHAROS_URL).mock(return_value=httpx.Response(200, json=pharos_response(tdl, drugs=drugs)))
    async with PharosAgent() as agent:
        evidence = await agent.collect("X")
    assert evidence is not None
    assert evidence.score == pytest.approx(expected)


@respx.mock
async def test_pharos_unknown_level_falls_back_to_tdark() -> None:
    respx.post(PHAROS_URL).mock(return_value=httpx.Response(200, json=pharos_response("Tweird")))
    async with PharosAgent() as agent:
        evidence = await agent.collect("X")
    assert evidence is not None
    assert evidence.development_level is DevelopmentLevel.TDARK


@respx.mock
@pytest.mark.parametrize(
    "payload",
    [{"data": {"target": None}}, {"errors": [{"message": "bad query"}]}],
)
async def test_pharos_missing_or_error_returns_none(payload: dict[str, object]) -> None:
    respx.post(PHAROS_URL).mock(return_value=httpx.Response(200, json=payload))
    async with PharosAgent() as agent:
        assert await agent.collect("X") is None


# --- DepMap ----------------------------------------------------------------------------

CSV_HEADER = "Gene,Dataset,Dependent Cell Lines,Cell Lines with Data,Strongly Selective,Common Essential\n"
CSV_BODY = (
    "BRCA1 (672),DependencyEnum.Chronos_Combined,10,100,5,False\n"
    "RPL5 (6125),DependencyEnum.Chronos_Combined,90,100,50,True\n"
    "ONLYRNAI (1),DependencyEnum.RNAi_merged,20,100,0,False\n"
)


def depmap_agent(tmp_path: Path) -> DepMapAgent:
    # cache_path in tmp_path: never touches the real ~/.agent4target cache
    return DepMapAgent(cache_path=str(tmp_path / "cache" / "depmap.csv"))


@respx.mock
async def test_depmap_downloads_parses_and_caches(tmp_path: Path) -> None:
    route = respx.get(DEPMAP_SUMMARY_URL).mock(return_value=httpx.Response(200, text=CSV_HEADER + CSV_BODY))
    agent = depmap_agent(tmp_path)
    evidence = await agent.collect("BRCA1")
    assert evidence is not None
    assert (evidence.n_dependent_lines, evidence.n_total_lines, evidence.n_strongly_selective) == (10, 100, 5)
    assert evidence.is_common_essential is False
    assert evidence.score == pytest.approx(0.6 * 0.10 + 0.4 * 0.05)
    assert (tmp_path / "cache" / "depmap.csv").exists()

    # A fresh agent reads the disk cache: no second download.
    again = await depmap_agent(tmp_path).collect("BRCA1")
    assert again is not None
    assert route.call_count == 1


@respx.mock
async def test_depmap_common_essential_is_penalised(tmp_path: Path) -> None:
    respx.get(DEPMAP_SUMMARY_URL).mock(return_value=httpx.Response(200, text=CSV_HEADER + CSV_BODY))
    evidence = await depmap_agent(tmp_path).collect("RPL5")
    assert evidence is not None
    assert evidence.is_common_essential is True
    assert evidence.metadata["penalty_reason"] == "common_essential"
    assert evidence.score == pytest.approx(0.6 * 0.9 + 0.4 * 0.5 - 0.25)


@respx.mock
async def test_depmap_falls_back_to_other_dataset(tmp_path: Path) -> None:
    respx.get(DEPMAP_SUMMARY_URL).mock(return_value=httpx.Response(200, text=CSV_HEADER + CSV_BODY))
    evidence = await depmap_agent(tmp_path).collect("ONLYRNAI")
    assert evidence is not None and evidence.n_dependent_lines == 20


@respx.mock
async def test_depmap_unknown_gene_returns_none(tmp_path: Path) -> None:
    respx.get(DEPMAP_SUMMARY_URL).mock(return_value=httpx.Response(200, text=CSV_HEADER + CSV_BODY))
    assert await depmap_agent(tmp_path).collect("NOPE") is None


@respx.mock
async def test_depmap_download_failure_returns_none_and_caches_nothing(tmp_path: Path) -> None:
    respx.get(DEPMAP_SUMMARY_URL).mock(return_value=httpx.Response(500))
    assert await depmap_agent(tmp_path).collect("BRCA1") is None
    assert not (tmp_path / "cache" / "depmap.csv").exists()


# --- PubMed + OpenAlex -----------------------------------------------------------------

OPENALEX_PAYLOAD = {
    "results": [
        {
            "concepts": [
                {"display_name": "Breast cancer", "score": 0.9},
                {"display_name": "Medicine", "score": 0.9},  # generic: filtered
                {"display_name": "Mutation", "score": 0.2},  # below 0.3: filtered
                {"display_name": "DNA repair", "score": 0.6},
            ]
        },
        {"concepts": [{"display_name": "Breast cancer", "score": 0.8}]},
    ]
}


@respx.mock
async def test_pubmed_parses_count_pmids_and_concepts() -> None:
    respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"count": "1000", "idlist": ["1", "2", "3"]}})
    )
    respx.get(OPENALEX_URL).mock(return_value=httpx.Response(200, json=OPENALEX_PAYLOAD))
    async with PubMedAgent(max_retries=2) as agent:
        evidence = await agent.collect("BRCA1")
    assert evidence is not None
    assert evidence.n_publications == 1000
    assert evidence.pmids == ["1", "2", "3"]
    assert evidence.query_used == "BRCA1[Gene] AND cancer"
    assert evidence.score == pytest.approx(math.log1p(1000) / LOG_CEILING)
    assert evidence.top_concepts == ["Breast cancer", "DNA repair"]
    assert evidence.cancer_types_mentioned == ["Breast cancer"]


@respx.mock
async def test_pubmed_uses_requested_disease_term() -> None:
    route = respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"count": "5", "idlist": []}})
    )
    respx.get(OPENALEX_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    async with PubMedAgent(disease_term="melanoma") as agent:
        evidence = await agent.collect("BRAF")
    assert evidence is not None and evidence.query_used == "BRAF[Gene] AND melanoma"
    assert route.calls.last.request.url.params["term"] == "BRAF[Gene] AND melanoma"


@respx.mock
async def test_pubmed_openalex_failure_is_not_fatal() -> None:
    respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"count": "100", "idlist": ["9"]}})
    )
    respx.get(OPENALEX_URL).mock(return_value=httpx.Response(500))
    async with PubMedAgent() as agent:
        evidence = await agent.collect("KRAS")
    assert evidence is not None
    assert evidence.n_publications == 100
    assert evidence.top_concepts == [] and evidence.cancer_types_mentioned == []


@respx.mock
@pytest.mark.parametrize("status", [400, 429, 500, 503])
async def test_pubmed_failed_search_is_no_data_not_zero(status: int) -> None:
    respx.get(ESEARCH_URL).mock(return_value=httpx.Response(status))
    openalex = respx.get(OPENALEX_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    async with PubMedAgent(max_retries=2) as agent:
        assert await agent.collect("BRCA1") is None
    assert openalex.call_count == 0  # no point enriching a failed search


@respx.mock
@pytest.mark.parametrize(
    "payload",
    [{}, {"esearchresult": {}}, {"esearchresult": {"ERROR": "Invalid db name"}}],
)
async def test_pubmed_response_without_count_is_no_data(payload: dict[str, object]) -> None:
    respx.get(ESEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    respx.get(OPENALEX_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    async with PubMedAgent() as agent:
        assert await agent.collect("BRCA1") is None


@respx.mock
async def test_pubmed_network_error_is_no_data() -> None:
    respx.get(ESEARCH_URL).mock(side_effect=httpx.ConnectError("down"))
    async with PubMedAgent(max_retries=2) as agent:
        assert await agent.collect("BRCA1") is None


@respx.mock
async def test_pubmed_genuine_zero_papers_is_still_evidence() -> None:
    """A real answer of '0 papers' is data (score 0.0); only a failed search is 'no data'."""
    respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"count": "0", "idlist": []}})
    )
    respx.get(OPENALEX_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    async with PubMedAgent() as agent:
        evidence = await agent.collect("OBSCURE1")
    assert evidence is not None
    assert evidence.n_publications == 0 and evidence.score == 0.0


def test_pubmed_normalisation_is_log_scaled_and_capped() -> None:
    agent = PubMedAgent()
    assert agent._normalize_count(0) == 0.0
    assert agent._normalize_count(-5) == 0.0
    assert agent._normalize_count(100_000) == pytest.approx(1.0)
    assert agent._normalize_count(10_000_000) == 1.0
    assert agent._normalize_count(10) < agent._normalize_count(1000)


# --- BaseAgent -------------------------------------------------------------------------


class _Probe(BaseAgent[EvidenceItem]):
    name = "probe"
    BASE_URL = "https://probe.test"

    async def collect(self, target_symbol: str, **kwargs: object) -> EvidenceItem | None:
        return None


@respx.mock
async def test_base_agent_retries_server_errors_then_succeeds() -> None:
    route = respx.get("https://probe.test/x").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"ok": True})]
    )
    async with _Probe(max_retries=3) as agent:
        assert await agent._get("/x") == {"ok": True}
    assert route.call_count == 2


@respx.mock
async def test_base_agent_raises_after_retries_exhausted() -> None:
    route = respx.get("https://probe.test/x").mock(side_effect=httpx.ConnectTimeout("slow"))
    async with _Probe(max_retries=3) as agent:
        with pytest.raises(RuntimeError, match="All 3 attempts failed"):
            await agent._get("/x")
    assert route.call_count == 3


@respx.mock
async def test_base_agent_does_not_retry_client_errors() -> None:
    route = respx.get("https://probe.test/x").mock(return_value=httpx.Response(404))
    async with _Probe(max_retries=3) as agent:
        with pytest.raises(httpx.HTTPStatusError):
            await agent._get("/x")
    assert route.call_count == 1


def test_clamp() -> None:
    assert BaseAgent.clamp(1.5) == 1.0
    assert BaseAgent.clamp(-0.3) == 0.0
    assert BaseAgent.clamp(0.742) == 0.742
