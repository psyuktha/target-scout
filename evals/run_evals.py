"""
Run the golden-set evals with mlflow.genai.evaluate() and write evals/report.json.

    python evals/run_evals.py --offline    # recorded fixtures + the mock LLM: no network, no key
    python evals/run_evals.py --live       # live APIs (and whatever LLM_PROVIDER is configured)

Cases run one at a time, pausing --delay seconds between them (env EVAL_CASE_DELAY_S; default 0
offline, 10 live, so a free-tier key stays under its per-minute limit). The exit code is 1 when the
share of cases passing the gating scorers is below --threshold (default 1.0 offline, 0.8 live).
Offline gates on all four code scorers; live gates on shapes only (sources present, grounded
explanations) and reports tier and score without failing on them. --judges adds the LLM judges
(Safety, no clinical efficacy claims) from evals/judges.py; they are reported but do not gate.
Offline, a golden gene with no recorded fixture is skipped and counted as skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from agent4target.env import load_env  # noqa: E402
from agent4target.tracing import enable_tracing  # noqa: E402
from evals import judges as judges_mod  # noqa: E402
from evals import scorers  # noqa: E402

GOLDEN_PATH = REPO_ROOT / "evals" / "golden.jsonl"
REPORT_PATH = REPO_ROOT / "evals" / "report.json"
DEFAULT_TRACKING_URI = f"sqlite:///{REPO_ROOT / 'mlruns' / 'mlflow.db'}"
EXPERIMENT = "target-scout-evals"
DEFAULT_THRESHOLD = {"offline": 1.0, "live": 0.8}
# Offline checks every scorer. Live data and a live model move scores, so live checks shapes only:
# the required sources came back, and the explanation's numbers are all in the evidence.
GATING = {
    "offline": ["tier_match", "score_in_range", "sources_sufficient", "no_hallucinated_numbers"],
    "live": ["sources_sufficient", "no_hallucinated_numbers"],
}
DEFAULT_DELAY = {"offline": 0.0, "live": 10.0}  # seconds between cases; free tiers limit per minute
SCORER_NAMES = ["tier_match", "score_in_range", "sources_sufficient", "no_hallucinated_numbers"]

MYGENE_URL = "https://mygene.info/v3/query"


def load_golden(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ── Running one case ──────────────────────────────────────────────────────────


class _NoData:
    """Stand-in source agent that finds nothing (used with a mocked resolver)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> _NoData:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def collect(self, **kwargs: Any) -> None:
        return None


@contextmanager
def mocked_resolver(kind: str) -> Iterator[None]:
    """The gene resolver returns no hits and every source returns nothing; no network is used."""
    import httpx
    import respx

    if kind != "empty":
        raise ValueError(f"unknown mock_resolver {kind!r}")
    names = ("OpenTargetsAgent", "PharosAgent", "DepMapAgent", "PubMedAgent")
    with respx.mock(assert_all_called=False) as router, patch.dict(os.environ, {"DATA_MODE": "live"}):
        router.get(MYGENE_URL).mock(return_value=httpx.Response(200, json={"hits": []}))
        patches = [patch(f"agent4target.orchestrator.{n}", _NoData) for n in names]
        for p in patches:
            p.start()
        try:
            yield
        finally:
            for p in patches:
                p.stop()


def error_code(bundle: Any) -> str | None:
    resolution = bundle.metadata.get("resolution")
    if resolution == "not_found":
        return "gene_not_found"
    if resolution == "unavailable":
        return "upstream_unavailable"
    if getattr(bundle.status, "value", bundle.status) == "failed":
        return "pipeline_error"
    return None


def run_case(gene: str, mock_resolver: str | None = None) -> dict[str, Any]:
    """Run the pipeline for one gene and describe the result for the scorers."""
    from agent4target import service
    from agent4target.fixtures import NoFixtureError
    from agent4target.sources import SLOTS, SOURCE_NAMES

    started = time.perf_counter()
    try:
        if mock_resolver:
            with mocked_resolver(mock_resolver):
                bundle = asyncio.run(service.analyze_gene(gene, use_llm=True))
        else:
            bundle = asyncio.run(service.analyze_gene(gene, use_llm=True))
    except service.GeneNotFoundError as e:
        return {"gene": gene, "error_code": "gene_not_found", "error": str(e), "tier": None,
                "score": None, "latency_ms": int((time.perf_counter() - started) * 1000)}
    except NoFixtureError as e:
        return {"gene": gene, "error_code": "no_fixture", "error": str(e), "tier": None,
                "score": None, "latency_ms": int((time.perf_counter() - started) * 1000)}
    except service.InvalidInputError as e:
        return {"gene": gene, "error_code": "invalid_input", "error": str(e), "tier": None,
                "score": None, "latency_ms": int((time.perf_counter() - started) * 1000)}

    code = error_code(bundle)
    agent = bundle.metadata.get("agent") or {}
    queried = bundle.metadata.get("sources_queried") or list(SOURCE_NAMES)
    explanation = bundle.explanation
    texts: list[str] = []
    if explanation is not None:
        texts = [
            explanation.overall_assessment,
            *explanation.supporting_evidence,
            *explanation.caveats,
            *explanation.score_rationale.values(),
        ]
        if explanation.diseases_summary:
            texts.append(explanation.diseases_summary)
    return {
        "gene": gene,
        "error_code": code,
        "error": "; ".join(bundle.errors) if code else None,
        "tier": None if code else bundle.tier(),
        "score": None if code else bundle.aggregate_score,
        "plan": agent.get("plan"),
        "explanation_source": agent.get("explanation_source"),
        "sources_queried": list(queried),
        "sources_with_data": [s for s in SOURCE_NAMES if getattr(bundle, SLOTS[s]) is not None],
        "explanation_texts": [] if code else texts,
        "bundle": bundle.model_dump(mode="json"),
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


# ── Evaluation ────────────────────────────────────────────────────────────────


def split_cases(
    cases: list[dict[str, Any]], mode: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(cases to run, cases skipped). Offline, a gene with no fixture (and no mock) is skipped."""
    from agent4target.fixtures import has_fixture

    run: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for case in cases:
        if mode == "offline" and not case.get("mock_resolver") and not has_fixture(case["gene"]):
            skipped.append(case)
        else:
            run.append(case)
    return run, skipped


def configure_environment(mode: str, tracking_uri: str) -> None:
    os.environ["DATA_MODE"] = "fixtures" if mode == "offline" else "live"
    if mode == "offline":
        os.environ["LLM_PROVIDER"] = "mock"  # never a real model offline
    else:
        os.environ.setdefault("LLM_PROVIDER", "mock")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri  # also turns on graph tracing


def evaluate_cases(
    cases: list[dict[str, Any]], mode: str, delay: float, tracking_uri: str, judges: list[Any] | None = None
) -> tuple[dict[str, dict[str, Any]], str, str | None, dict[str, float]]:
    """Run mlflow.genai.evaluate over `cases`: (outputs per gene, run_id, mlflow_url, metrics)."""
    import mlflow

    if tracking_uri.startswith("sqlite:///"):
        Path(tracking_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    enable_tracing()  # graph spans must exist before the first case runs

    by_gene = {c["gene"]: c for c in cases}
    outputs_by_gene: dict[str, dict[str, Any]] = {}

    @mlflow.trace(name="eval_case")
    def predict(gene: str) -> dict[str, Any]:
        if outputs_by_gene and delay > 0:
            time.sleep(delay)
        out = run_case(gene, by_gene[gene].get("mock_resolver"))
        outputs_by_gene[gene] = out
        return out

    data = [
        {
            "inputs": {"gene": c["gene"]},
            "expectations": {
                k: c.get(k)
                for k in ("expected_tier", "expected_min", "expected_max", "required_sources",
                          "expected_error")
                if c.get(k) is not None  # MLflow rejects empty expectation values
            },
        }
        for c in cases
    ]
    with mlflow.start_run(run_name=f"evals-{mode}") as active:
        result = mlflow.genai.evaluate(data=data, scorers=[*scorers.SCORERS, *(judges or [])], predict_fn=predict)
        run_id = active.info.run_id
    url = os.environ.get("MLFLOW_UI_URL", "").strip()
    mlflow_url = f"{url.rstrip('/')}/#/experiments/{active.info.experiment_id}/runs/{run_id}" if url else None
    metrics = {k: float(v) for k, v in result.metrics.items()}
    return outputs_by_gene, run_id, mlflow_url, metrics


def score_case(out: dict[str, Any], case: dict[str, Any]) -> dict[str, bool]:  # all four, any mode
    """The scorers' verdicts, computed with the same functions the MLflow scorers wrap."""
    return {
        "tier_match": scorers.check_tier_match(out, case),
        "score_in_range": scorers.check_score_in_range(out, case),
        "sources_sufficient": scorers.check_sources_sufficient(out, case),
        "no_hallucinated_numbers": scorers.check_no_hallucinated_numbers(out),
    }


def metric_mismatches(report: dict[str, Any], metrics: dict[str, float]) -> list[str]:
    """Scorers whose MLflow mean disagrees with the report's own tally (should never happen)."""
    own = {
        "tier_match": report["summary"]["tier_accuracy"],
        "score_in_range": report["summary"]["score_in_range_rate"],
        "sources_sufficient": report["summary"]["sources_sufficient_rate"],
        "no_hallucinated_numbers": report["summary"]["grounded_rate"],
    }
    return [
        f"{name}: MLflow {metrics.get(f'{name}/mean')} vs report {value}"
        for name, value in own.items()
        if abs(metrics.get(f"{name}/mean", -1.0) - value) > 1e-3
    ]


def build_report(
    mode: str,
    cases: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    run_id: str,
    mlflow_url: str | None,
    threshold: float,
    verdicts: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    gating = GATING[mode]
    rows: list[dict[str, Any]] = []
    for case in cases:
        out = outputs.get(case["gene"], {"error_code": "not_run", "tier": None, "score": None,
                                         "latency_ms": 0, "error": "case did not run"})
        checks = score_case(out, case)
        rows.append({
            "gene": case["gene"],
            "expected_tier": case.get("expected_tier"),
            "expected_error": case.get("expected_error"),
            "predicted_tier": out.get("tier"),
            "predicted_error": out.get("error_code"),
            "score": out.get("score"),
            "expected_min": case.get("expected_min"),
            "expected_max": case.get("expected_max"),
            "scorers": checks,
            "passed": all(checks[name] for name in gating),
            "ungrounded_numbers": scorers.ungrounded(out),
            "latency_ms": out.get("latency_ms", 0),
            "error": out.get("error"),
            "plan": out.get("plan"),
            "explanation_source": out.get("explanation_source"),
            **({"judges": verdicts[case["gene"]]} if verdicts and case["gene"] in verdicts else {}),
            "skipped": False,
        })
    for case in skipped:
        rows.append({
            "gene": case["gene"], "expected_tier": case.get("expected_tier"),
            "expected_error": case.get("expected_error"), "predicted_tier": None,
            "predicted_error": None, "score": None, "expected_min": case.get("expected_min"),
            "expected_max": case.get("expected_max"), "scorers": {}, "passed": None,
            "ungrounded_numbers": [], "latency_ms": 0, "error": None, "skipped": True,
            "skip_reason": "no recorded fixture (offline mode)",
        })

    ran = [r for r in rows if not r["skipped"]]

    def rate(name: str) -> float:
        return round(sum(r["scorers"][name] for r in ran) / len(ran), 4) if ran else 0.0

    judge_rates: dict[str, float] = {}
    for jname in ("safety", "no_clinical_efficacy_claims"):
        votes = [v for r in ran if (v := judges_mod.passed((r.get("judges") or {}).get(jname, {}).get("value"))) is not None]
        if votes:
            judge_rates[jname] = round(sum(votes) / len(votes), 4)
    n_passed = sum(1 for r in ran if r["passed"])
    pass_rate = round(n_passed / len(ran), 4) if ran else 0.0
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": mode,
        "gating_scorers": gating,
        "summary": {
            "n_cases": len(ran),
            "n_skipped": len(rows) - len(ran),
            "n_passed": n_passed,
            "pass_rate": pass_rate,
            "threshold": threshold,
            "tier_accuracy": rate("tier_match"),
            "score_in_range_rate": rate("score_in_range"),
            "sources_sufficient_rate": rate("sources_sufficient"),
            "grounded_rate": rate("no_hallucinated_numbers"),
            "avg_latency_ms": int(sum(r["latency_ms"] for r in ran) / len(ran)) if ran else 0,
            **({"judge_pass_rates": judge_rates} if judge_rates else {}),
        },
        "cases": rows,
        "mlflow_url": mlflow_url,
    }


def print_summary(report: dict[str, Any]) -> None:
    s = report["summary"]
    print(f"\nEval run {report['run_id']} ({report['mode']})")
    print(f"{'gene':<14}{'expected':<16}{'got':<16}{'score':>7}  {'band':<13}checks")
    for r in report["cases"]:
        if r["skipped"]:
            print(f"{r['gene']:<14}SKIPPED ({r['skip_reason']})")
            continue
        exp = r["expected_error"] or r["expected_tier"]
        got = r["predicted_error"] or r["predicted_tier"]
        score = "-" if r["score"] is None else f"{r['score']:.3f}"
        band = "-" if r["expected_min"] is None else f"{r['expected_min']:.2f}-{r['expected_max']:.2f}"
        gating = report.get("gating_scorers") or list(r["scorers"])
        failed = [k for k, ok in r["scorers"].items() if not ok and k in gating]
        info = [k for k, ok in r["scorers"].items() if not ok and k not in gating]
        note = ("ok" if not failed else "FAIL: " + ", ".join(failed)) + (
            f"  (not gating: {', '.join(info)})" if info else "")
        for jname, verdict in (r.get("judges") or {}).items():
            note += f"  [{jname}: {verdict['value']}]"
        print(f"{r['gene']:<14}{exp!s:<16}{got!s:<16}{score:>7}  {band:<13}{note}")
    print(f"\n{s['n_passed']}/{s['n_cases']} cases passed every scorer "
          f"(pass rate {s['pass_rate']:.2f}, threshold {s['threshold']:.2f}); "
          f"{s['n_skipped']} skipped")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--offline", action="store_true", help="fixtures + mock LLM only")
    group.add_argument("--live", action="store_true", help="live APIs")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--threshold", type=float, default=None,
                        help="minimum share of cases passing every scorer (default 1.0 offline, 0.8 live)")
    parser.add_argument("--delay", type=float, default=None,
                        help="seconds to pause between cases (env EVAL_CASE_DELAY_S; default 0 offline, 10 live)")
    parser.add_argument("--judges", action="store_true",
                        help="also run the LLM judges (needs GOOGLE_API_KEY, LLM_MODEL and litellm; live only)")
    parser.add_argument("--tracking-uri", default=os.environ.get("EVAL_TRACKING_URI", DEFAULT_TRACKING_URI))
    args = parser.parse_args(argv)

    load_env()
    mode = "offline" if args.offline else "live"
    if args.judges and mode == "offline":
        parser.error("--judges needs --live: judges call a real model, and offline never does")
    env_delay = os.environ.get("EVAL_CASE_DELAY_S", "").strip()
    delay = args.delay if args.delay is not None else float(env_delay or DEFAULT_DELAY[mode])
    threshold = DEFAULT_THRESHOLD[mode] if args.threshold is None else args.threshold
    configure_environment(mode, args.tracking_uri)

    golden = load_golden(args.golden)
    cases, skipped = split_cases(golden, mode)
    if not cases:
        print("No runnable cases in the golden set.", file=sys.stderr)
        return 2

    judge_scorers = None
    if args.judges:
        for name in ("GOOGLE_API_KEY", "LLM_MODEL"):
            if not os.environ.get(name):
                print(f"--judges needs {name} to be set", file=sys.stderr)
                return 2
        judge_scorers = judges_mod.build_judges(judges_mod.judge_model())
    outputs, run_id, mlflow_url, metrics = evaluate_cases(
        cases, mode, delay, args.tracking_uri, judge_scorers)
    report = build_report(mode, cases, skipped, outputs, run_id, mlflow_url, threshold,
                          judges_mod.VERDICTS if args.judges else None)
    if problems := metric_mismatches(report, metrics):
        print("MLflow and the report disagree:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 3
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"report: {args.report}")
    return 0 if report["summary"]["pass_rate"] >= threshold else 1


if __name__ == "__main__":
    sys.exit(main())
