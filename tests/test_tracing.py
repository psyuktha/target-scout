"""MLflow tracing is switched on only by MLFLOW_TRACKING_URI, once, and never breaks a run."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from agent4target import tracing


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    tracing.reset_for_tests()
    yield
    tracing.reset_for_tests()


def test_disabled_without_a_tracking_uri() -> None:
    with patch("mlflow.langchain.autolog") as autolog:
        assert tracing.enable_tracing() is False
    autolog.assert_not_called()


def test_blank_tracking_uri_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "   ")
    with patch("mlflow.langchain.autolog") as autolog:
        assert tracing.enable_tracing() is False
    autolog.assert_not_called()


def test_enabled_with_a_tracking_uri_sets_up_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "my-exp")
    with (
        patch("mlflow.set_tracking_uri") as set_uri,
        patch("mlflow.set_experiment") as set_exp,
        patch("mlflow.langchain.autolog") as autolog,
    ):
        assert tracing.enable_tracing() is True
    set_uri.assert_called_once_with("http://localhost:5000")
    set_exp.assert_called_once_with("my-exp")
    autolog.assert_called_once_with()


def test_enabling_twice_autologs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    with (
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.langchain.autolog") as autolog,
    ):
        assert tracing.enable_tracing() is True
        assert tracing.enable_tracing() is True
    autolog.assert_called_once()


def test_a_broken_mlflow_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    with (
        patch("mlflow.set_tracking_uri", side_effect=RuntimeError("boom")),
        patch("mlflow.langchain.autolog", MagicMock()),
    ):
        assert tracing.enable_tracing() is False


async def test_orchestrator_enables_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent4target.orchestrator import Orchestrator

    with patch("agent4target.orchestrator.enable_tracing") as enable:
        Orchestrator()
    enable.assert_called_once_with()


def test_experiment_id_is_known_only_while_tracing_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tracing.experiment_id() is None
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    fake = MagicMock(experiment_id="42")
    with (
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment", return_value=fake),
        patch("mlflow.langchain.autolog"),
    ):
        tracing.enable_tracing()
    assert tracing.experiment_id() == "42"
    tracing.reset_for_tests()
    assert tracing.experiment_id() is None
