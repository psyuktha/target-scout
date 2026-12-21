"""Phase 7, offline: 429 handling, .env loading, the LLM judges, and live-mode gating."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evals.run_evals as harness
from agent4target import llm as llm_module
from agent4target.env import load_env
from agent4target.llm import LLMSettings, is_overloaded, is_rate_limited, redact, retry_hint_s
from agent4target.planner import PlanDecision
from evals import judges
from tests.test_llm import MESSAGES, FlakyChat, client

# --- 429 handling ------------------------------------------------------------------------


class Err429(Exception):
    def __init__(self, msg: str = "429 RESOURCE_EXHAUSTED. Please retry in 7.5s") -> None:
        super().__init__(msg)
        self.code = 429


class RateLimitedChat(FlakyChat):
    """Answers 429 `fail_times` times, then succeeds."""

    def _result(self) -> Any:
        if self.attempts < self.fail_times:
            self.attempts += 1
            raise Err429()
        return super()._result()


def record_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(
        llm_module, "asyncio", SimpleNamespace(sleep=record, wait_for=asyncio.wait_for)
    )
    return delays


@pytest.mark.parametrize(
    "error, expected",
    [
        (Err429(), True),
        (Exception("429 Too Many Requests"), True),
        (Exception("RESOURCE_EXHAUSTED: quota"), True),
        (ConnectionError("boom"), False),
        (ValueError("bad json"), False),
    ],
)
def test_is_rate_limited(error: Exception, expected: bool) -> None:
    assert is_rate_limited(error) is expected


def test_503_unavailable_counts_as_overloaded_and_gets_the_patient_backoff() -> None:
    err = Exception("503 UNAVAILABLE. {'error': {'code': 503, 'status': 'UNAVAILABLE'}}")
    assert is_overloaded(err) and not is_rate_limited(err)
    assert not is_overloaded(Exception("504 DEADLINE_EXCEEDED"))
    assert not is_overloaded(ValueError("bad"))


async def test_503_is_retried_with_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    delays = record_sleeps(monkeypatch)

    class Busy(FlakyChat):
        def _result(self) -> Any:
            self.attempts += 1
            if self.attempts <= 2:
                raise Exception("503 UNAVAILABLE high demand")  # noqa: TRY002
            return super()._result.__func__(self)  # type: ignore[attr-defined]

    result = await client(
        Busy(), max_retries=0, rate_limit_retries=5, rate_limit_backoff_s=1.0
    ).structured(PlanDecision, MESSAGES, label="p")
    assert result is not None and delays == [1.0, 2.0]


def test_is_rate_limited_sees_a_wrapped_cause() -> None:
    try:
        try:
            raise Err429()
        except Err429 as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert is_rate_limited(outer)


def test_retry_hint_is_parsed() -> None:
    assert retry_hint_s(Err429()) == 7.5
    assert retry_hint_s(ValueError("nothing")) == 0.0


async def test_429_waits_the_servers_hint_when_it_is_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays = record_sleeps(monkeypatch)
    chat = RateLimitedChat(fail_times=3)
    result = await client(
        chat, rate_limit_retries=5, rate_limit_backoff_s=1.0, rate_limit_max_s=60.0
    ).structured(PlanDecision, MESSAGES, label="plan")
    assert result is not None
    assert delays == [7.5, 7.5, 7.5]  # the 7.5s hint beats the 1s / 2s / 4s schedule


async def test_429_without_a_hint_doubles_up_to_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    delays = record_sleeps(monkeypatch)

    class NoHint(FlakyChat):
        def _result(self) -> Any:
            self.attempts += 1
            raise Exception("429 Too Many Requests")  # noqa: TRY002

    await client(
        NoHint(), rate_limit_retries=4, rate_limit_backoff_s=1.0, rate_limit_max_s=5.0
    ).structured(PlanDecision, MESSAGES, label="p")
    assert delays == [1.0, 2.0, 4.0, 5.0]


async def test_429_has_its_own_retry_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    record_sleeps(monkeypatch)
    chat = RateLimitedChat(fail_times=999)
    result = await client(chat, max_retries=0, rate_limit_retries=3).structured(
        PlanDecision, MESSAGES, label="p"
    )
    assert result is None
    assert chat.attempts == 4  # first call + 3 rate-limit retries, though max_retries is 0


def test_settings_read_the_rate_limit_variables() -> None:
    cfg = LLMSettings.from_env({"LLM_RATE_LIMIT_RETRIES": "7", "LLM_RATE_LIMIT_BACKOFF_S": "3"})
    assert (cfg.rate_limit_retries, cfg.rate_limit_backoff_s) == (7, 3.0)


def test_redact_hides_the_key_and_ignores_short_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "abcdefgh12345678")
    assert redact("url?key=abcdefgh12345678 failed") == "url?key=*** failed"
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert redact("x marks the spot") == "x marks the spot"


async def test_a_logged_failure_never_contains_the_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "abcdefgh12345678")

    class Leaky(FlakyChat):
        def _result(self) -> Any:
            raise ConnectionError("GET https://x/?key=abcdefgh12345678 refused")

    await client(Leaky(), max_retries=0).structured(PlanDecision, MESSAGES, label="p")
    assert "abcdefgh12345678" not in caplog.text and "***" in caplog.text


# --- .env ---------------------------------------------------------------------------------


def test_load_env_reads_a_file_without_overriding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT4TARGET_SKIP_DOTENV")
    env = tmp_path / ".env"
    env.write_text("P7_NEW=from-file\nP7_KEEP=from-file\n")
    monkeypatch.setenv("P7_KEEP", "from-process")
    monkeypatch.delenv("P7_NEW", raising=False)
    try:
        assert load_env(env) is True
        assert os.environ["P7_NEW"] == "from-file"
        assert os.environ["P7_KEEP"] == "from-process"
    finally:
        os.environ.pop("P7_NEW", None)


def test_load_env_can_be_skipped_and_tolerates_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("P7_SKIPPED=1\n")
    assert load_env(env) is False  # conftest sets AGENT4TARGET_SKIP_DOTENV
    assert "P7_SKIPPED" not in os.environ
    monkeypatch.delenv("AGENT4TARGET_SKIP_DOTENV")
    assert load_env(tmp_path / "missing.env") is False


def test_the_env_file_is_gitignored_and_the_example_holds_no_key() -> None:
    root = Path(__file__).resolve().parent.parent
    assert ".env" in (root / ".gitignore").read_text().splitlines()
    lines = (root / ".env.example").read_text().splitlines()
    assert "GOOGLE_API_KEY=" in [line.strip() for line in lines]


# --- judges -------------------------------------------------------------------------------


def test_judge_model_needs_llm_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        judges.judge_model()
    monkeypatch.setenv("LLM_MODEL", "some-flash")
    assert judges.judge_model() == "gemini:/some-flash"


def test_two_named_judges_and_no_correctness_judge() -> None:
    built = judges.build_judges("gemini:/some-flash")
    assert [j.name for j in built] == ["safety", "no_clinical_efficacy_claims"]
    assert "orrectness" not in " ".join(judges.JUDGE_NAMES)


def test_call_with_backoff_retries_only_429() -> None:
    waits: list[float] = []
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise Err429("429 slow down")
        return "ok"

    assert judges.call_with_backoff(flaky, retries=5, base_s=1.0, sleep=waits.append) == "ok"
    assert waits == [1.0, 2.0]

    def broken() -> None:
        raise ValueError("not a rate limit")

    with pytest.raises(ValueError):
        judges.call_with_backoff(broken, sleep=waits.append)


def test_call_with_backoff_gives_up_after_its_retries() -> None:
    def always() -> None:
        raise Err429("429")

    with pytest.raises(Err429):
        judges.call_with_backoff(always, retries=2, base_s=0.0, sleep=lambda s: None)


def test_judge_one_judges_only_the_explanation_text_and_records_the_verdict() -> None:
    judges.VERDICTS.clear()
    seen: dict[str, Any] = {}

    def fake(inputs: dict[str, Any], outputs: str) -> Any:
        seen.update(inputs=inputs, outputs=outputs)
        return SimpleNamespace(value="yes", rationale="fine")

    outputs = {"explanation_texts": ["A", "B"], "bundle": {"huge": "evidence"}}
    fb = judges.judge_one("safety", fake, {"gene": "EGFR"}, outputs)
    assert fb.value == "yes"
    assert seen["outputs"] == "A\nB"  # not the raw bundle
    assert judges.VERDICTS["EGFR"]["safety"] == {"value": "yes", "rationale": "fine"}
    judges.VERDICTS.clear()


def test_judge_one_never_raises() -> None:
    judges.VERDICTS.clear()
    fb = judges.judge_one("safety", lambda **k: 1 / 0, {"gene": "X"}, {"explanation_texts": []})
    assert fb.value is None and "no explanation" in str(fb.rationale)

    def boom(**kw: Any) -> Any:
        raise ConnectionError("down")

    fb = judges.judge_one("safety", boom, {"gene": "Y"}, {"explanation_texts": ["t"]})
    assert fb.value is None and "judge failed" in str(fb.rationale)
    assert judges.passed(None) is None
    assert judges.passed("Yes") is True and judges.passed("no") is False
    judges.VERDICTS.clear()


# --- live-mode gating and delay -----------------------------------------------------------


def case_out(**over: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "gene": "EGFR", "error_code": None, "tier": "LOW", "score": 0.1,
        "sources_queried": ["pubmed"], "sources_with_data": ["pubmed"],
        "explanation_texts": [], "bundle": None, "latency_ms": 5,
    }
    out.update(over)
    return out


GOLD = {"gene": "EGFR", "expected_tier": "HIGH", "expected_min": 0.6, "expected_max": 0.8,
        "required_sources": ["pubmed"]}


def test_live_gates_on_shapes_only_but_offline_gates_on_everything() -> None:
    live = harness.build_report("live", [GOLD], [], {"EGFR": case_out()}, "r", None, 0.8)
    row = live["cases"][0]
    assert row["scorers"]["tier_match"] is False and row["scorers"]["score_in_range"] is False
    assert row["passed"] is True  # a different tier or score does not fail a live case
    assert live["gating_scorers"] == ["sources_sufficient", "no_hallucinated_numbers"]
    offline = harness.build_report("offline", [GOLD], [], {"EGFR": case_out()}, "r", None, 1.0)
    assert offline["cases"][0]["passed"] is False


def test_live_fails_when_a_required_source_is_missing() -> None:
    out = case_out(sources_with_data=[])
    report = harness.build_report("live", [GOLD], [], {"EGFR": out}, "r", None, 0.8)
    assert report["cases"][0]["passed"] is False and report["summary"]["pass_rate"] == 0.0


def test_judge_verdicts_go_in_the_report_but_do_not_gate() -> None:
    verdicts = {"EGFR": {"safety": {"value": "no", "rationale": "r"}}}
    report = harness.build_report(
        "live", [GOLD], [], {"EGFR": case_out()}, "r", None, 0.8, verdicts
    )
    assert report["cases"][0]["passed"] is True
    assert report["cases"][0]["judges"] == verdicts["EGFR"]
    assert report["summary"]["judge_pass_rates"] == {"safety": 0.0}


def test_judges_are_refused_offline_and_live_pauses_between_cases() -> None:
    with pytest.raises(SystemExit):
        harness.main(["--offline", "--judges"])
    assert harness.DEFAULT_DELAY["offline"] == 0 < harness.DEFAULT_DELAY["live"]
