"""The eval scorers, the golden set, and the harness (run offline against the fixtures)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import evals.run_evals as harness
from agent4target.fixtures import available_genes
from agent4target.schemas import HIGH_THRESHOLD, MEDIUM_THRESHOLD
from agent4target.sources import SOURCE_NAMES
from evals import scorers
from tests.conftest import load_fixture

GOLDEN = harness.GOLDEN_PATH
MANIFEST = json.loads((Path(__file__).parent / "fixtures" / "manifest.json").read_text())


def golden_cases() -> list[dict[str, Any]]:
    return harness.load_golden(GOLDEN)


# ── Scorers ───────────────────────────────────────────────────────────────────

EXPECT = {"expected_tier": "HIGH", "expected_min": 0.6, "expected_max": 0.8,
          "required_sources": ["open_targets", "depmap"]}


def good_output(**over: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"error_code": None, "tier": "HIGH", "score": 0.7,
                           "sources_queried": list(SOURCE_NAMES),
                           "sources_with_data": list(SOURCE_NAMES),
                           "explanation_texts": [], "bundle": None}
    out.update(over)
    return out


def test_tier_match() -> None:
    assert scorers.check_tier_match(good_output(), EXPECT)
    assert not scorers.check_tier_match(good_output(tier="LOW"), EXPECT)
    assert not scorers.check_tier_match(good_output(error_code="gene_not_found", tier=None), EXPECT)


def test_tier_match_for_an_error_case_compares_the_error_code() -> None:
    expect = {"expected_error": "gene_not_found"}
    assert scorers.check_tier_match(good_output(error_code="gene_not_found", tier=None), expect)
    assert not scorers.check_tier_match(good_output(error_code="upstream_unavailable"), expect)
    assert not scorers.check_tier_match(good_output(), expect)


@pytest.mark.parametrize(
    ("score", "ok"),
    [(0.6, True), (0.8, True), (0.7, True), (0.5999, False), (0.8001, False), (None, False)],
)
def test_score_in_range_is_inclusive(score: float | None, ok: bool) -> None:
    assert scorers.check_score_in_range(good_output(score=score), EXPECT) is ok


def test_score_in_range_for_an_error_case_wants_no_score() -> None:
    expect = {"expected_error": "gene_not_found"}
    assert scorers.check_score_in_range(good_output(score=None), expect)
    assert not scorers.check_score_in_range(good_output(score=0.0), expect)


def test_sources_sufficient_needs_queried_and_data() -> None:
    assert scorers.check_sources_sufficient(good_output(), EXPECT)
    # the planner left a required source out
    assert not scorers.check_sources_sufficient(
        good_output(sources_queried=["pharos", "pubmed"]), EXPECT)
    # queried, but it came back empty
    assert not scorers.check_sources_sufficient(
        good_output(sources_with_data=["open_targets"]), EXPECT)
    # extra sources do no harm, and nothing required is trivially fine
    assert scorers.check_sources_sufficient(good_output(), {"required_sources": []})


def grounded_output(text: str, gene: str = "EGFR") -> dict[str, Any]:
    bundle = load_fixture(gene)
    return good_output(explanation_texts=[text], bundle=bundle.model_dump(mode="json"))


def test_no_hallucinated_numbers_accepts_evidence_figures() -> None:
    bundle = load_fixture("EGFR")
    assert bundle.literature_evidence is not None
    n = bundle.literature_evidence.n_publications
    out = grounded_output(f"{n:,} publications; weights 35% and 0.30; cut-offs 0.65 and 0.35.")
    assert scorers.check_no_hallucinated_numbers(out)


def test_no_hallucinated_numbers_flags_invented_figures() -> None:
    out = grounded_output("It was cited in 91,234 papers and scores 0.9999.")
    assert not scorers.check_no_hallucinated_numbers(out)
    assert scorers.ungrounded(out) == ["91,234", "0.9999"]


def test_no_hallucinated_numbers_matches_displayed_precision() -> None:
    bundle = load_fixture("EGFR")
    assert bundle.genetic_evidence is not None
    score = bundle.genetic_evidence.top_disease_score
    out = grounded_output(f"top association {score:.2f} ({score * 100:.1f}%)")
    assert scorers.check_no_hallucinated_numbers(out)
    wrong = grounded_output(f"top association {score + 0.07:.2f}")
    assert not scorers.check_no_hallucinated_numbers(wrong)


def test_no_hallucinated_numbers_has_nothing_to_check_without_text() -> None:
    assert scorers.check_no_hallucinated_numbers(good_output())


def test_mlflow_scorer_objects_are_registered() -> None:
    names = {s.name for s in scorers.SCORERS}
    assert names == {"tier_match", "score_in_range", "sources_sufficient",
                     "no_hallucinated_numbers"}


# ── Golden set ────────────────────────────────────────────────────────────────


def test_golden_has_a_case_for_every_fixture_and_one_invalid_symbol() -> None:
    cases = golden_cases()
    by_gene = {c["gene"]: c for c in cases}
    assert len(by_gene) == len(cases), "duplicate genes in golden.jsonl"
    assert set(available_genes()) <= set(by_gene)
    invalid = [c for c in cases if c["expected_error"]]
    assert [c["expected_error"] for c in invalid] == ["gene_not_found"]
    assert invalid[0]["mock_resolver"] == "empty"
    assert invalid[0]["gene"] not in available_genes()


def test_golden_required_sources_match_the_fixture_manifest() -> None:
    for case in golden_cases():
        if case["expected_error"]:
            assert case["required_sources"] == []
        else:
            assert case["required_sources"] == MANIFEST[case["gene"]]["sources_with_data"]


def test_golden_bands_bracket_the_snapshot_and_agree_with_the_tier() -> None:
    for case in golden_cases():
        if case["expected_error"]:
            continue
        snap = case["snapshot_score"]
        assert case["expected_min"] <= snap <= case["expected_max"]
        tier = ("HIGH" if snap >= HIGH_THRESHOLD else "MEDIUM" if snap >= MEDIUM_THRESHOLD
                else "LOW")
        assert case["expected_tier"] == tier


def test_golden_flags_every_fragile_or_incomplete_case() -> None:
    for case in golden_cases():
        if case["expected_error"]:
            assert case["flags"]
            continue
        near = min(abs(case["snapshot_score"] - c) for c in (HIGH_THRESHOLD, MEDIUM_THRESHOLD))
        if near <= 0.05 or len(case["required_sources"]) < len(SOURCE_NAMES):
            assert case["flags"], f"{case['gene']} should be flagged"


def test_golden_matches_what_the_generator_would_write(tmp_path: Path) -> None:
    """golden.jsonl is generated, never hand-edited: regenerating gives the same file."""
    import evals.build_golden as build

    cases = [build.case_for(g) for g in sorted(available_genes())] + [build.invalid_case()]
    assert [json.loads(line) for line in GOLDEN.read_text().splitlines()] == cases


# ── Harness ───────────────────────────────────────────────────────────────────


def test_split_cases_skips_offline_genes_without_a_fixture() -> None:
    cases = [{"gene": "EGFR"}, {"gene": "ABCD1"},
             {"gene": "ZZZ", "mock_resolver": "empty"}]
    run, skipped = harness.split_cases(cases, "offline")
    assert [c["gene"] for c in run] == ["EGFR", "ZZZ"]
    assert [c["gene"] for c in skipped] == ["ABCD1"]
    run, skipped = harness.split_cases(cases, "live")
    assert len(run) == 3 and skipped == []


def test_run_case_reports_a_missing_fixture_as_an_error_not_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")
    out = harness.run_case("ABCD1")
    assert out["error_code"] == "no_fixture"
    assert out["score"] is None and out["tier"] is None


def test_run_case_with_a_mocked_empty_resolver_is_gene_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_MODE", "fixtures")  # the mock switches to live for this case only
    out = harness.run_case("ZZZNOTAGENE9", "empty")
    assert out["error_code"] == "gene_not_found"
    assert out["score"] is None


def make_golden(tmp_path: Path, tweak: dict[str, dict[str, Any]] | None = None,
                genes: tuple[str, ...] = ("EGFR", "ZZZNOTAGENE9")) -> Path:
    cases = {c["gene"]: c for c in golden_cases()}
    rows = []
    for gene in genes:
        row = dict(cases[gene]) if gene in cases else {
            **cases["EGFR"], "gene": gene, "flags": []}
        row.update((tweak or {}).get(gene, {}))
        rows.append(row)
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """main() sets DATA_MODE, LLM_PROVIDER and MLFLOW_TRACKING_URI; undo that afterwards."""
    for var in ("DATA_MODE", "LLM_PROVIDER", "MLFLOW_TRACKING_URI"):
        monkeypatch.setenv(var, "x")
    from agent4target import tracing

    tracing.reset_for_tests()
    return tmp_path


def run_main(tmp_path: Path, golden: Path, *extra: str) -> tuple[int, dict[str, Any]]:
    report = tmp_path / "report.json"
    code = harness.main([
        "--offline", "--golden", str(golden), "--report", str(report),
        "--tracking-uri", f"sqlite:///{tmp_path / 'mlflow.db'}", *extra,
    ])
    return code, json.loads(report.read_text())


def test_offline_run_passes_and_writes_the_report(isolated_env: Path) -> None:
    code, report = run_main(isolated_env, make_golden(isolated_env))
    assert code == 0
    assert report["mode"] == "offline"
    assert set(report) == {"run_id", "created_at", "mode", "gating_scorers", "summary", "cases",
                           "mlflow_url"}
    summary = report["summary"]
    assert summary["n_cases"] == 2 and summary["n_skipped"] == 0
    assert summary["tier_accuracy"] == summary["score_in_range_rate"] == 1.0
    assert summary["grounded_rate"] == 1.0
    egfr = next(c for c in report["cases"] if c["gene"] == "EGFR")
    assert egfr["expected_tier"] == egfr["predicted_tier"] == "HIGH"
    assert egfr["expected_min"] <= egfr["score"] <= egfr["expected_max"]
    assert all(egfr["scorers"].values()) and egfr["error"] is None
    invalid = next(c for c in report["cases"] if c["gene"] == "ZZZNOTAGENE9")
    assert invalid["predicted_error"] == "gene_not_found" and invalid["score"] is None


def test_offline_run_fails_when_a_golden_expectation_is_lowered(isolated_env: Path) -> None:
    """The harness can fail: push EGFR's band above its real score and the run exits non-zero."""
    snapshot = next(c for c in golden_cases() if c["gene"] == "EGFR")["snapshot_score"]
    golden = make_golden(isolated_env, {"EGFR": {"expected_min": snapshot + 0.1,
                                                  "expected_max": 1.0}})
    code, report = run_main(isolated_env, golden)
    assert code == 1
    egfr = next(c for c in report["cases"] if c["gene"] == "EGFR")
    assert egfr["scorers"]["score_in_range"] is False and egfr["passed"] is False
    assert report["summary"]["pass_rate"] == 0.5


def test_a_wrong_expected_tier_fails_the_run(isolated_env: Path) -> None:
    golden = make_golden(isolated_env, {"EGFR": {"expected_tier": "LOW"}})
    code, report = run_main(isolated_env, golden)
    assert code == 1 and report["summary"]["tier_accuracy"] == 0.5


def test_threshold_is_configurable_and_genes_without_fixtures_are_skipped(
    isolated_env: Path,
) -> None:
    golden = make_golden(isolated_env, {"EGFR": {"expected_tier": "LOW"}},
                         genes=("EGFR", "KRAS", "ABCD1"))
    code, report = run_main(isolated_env, golden, "--threshold", "0.5")
    assert code == 0  # 1 of 2 runnable cases passes
    summary = report["summary"]
    assert (summary["n_cases"], summary["n_skipped"], summary["n_passed"]) == (2, 1, 1)
    skipped = next(c for c in report["cases"] if c["gene"] == "ABCD1")
    assert skipped["skipped"] is True and "fixture" in skipped["skip_reason"]


def test_the_harness_never_writes_to_results(isolated_env: Path) -> None:
    results = Path(__file__).resolve().parent.parent / "results"
    before = sorted(p.name for p in results.iterdir())
    run_main(isolated_env, make_golden(isolated_env, genes=("EGFR",)))
    assert sorted(p.name for p in results.iterdir()) == before
