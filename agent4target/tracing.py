"""
MLflow tracing: one autolog call makes every graph run a trace with a span per node (and per LLM
call). Enabled only when MLFLOW_TRACKING_URI is set, so offline use costs nothing.

    MLFLOW_TRACKING_URI=http://localhost:5000 python run.py EGFR
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT = "target-scout"

_enabled_for: str | None = None
_experiment_id: str | None = None


def tracing_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "").strip()


def enable_tracing() -> bool:
    """
    Turn on mlflow.langchain.autolog() if MLFLOW_TRACKING_URI is set. Idempotent, and never raises:
    a missing or broken MLflow must not stop a scoring run. Returns True when tracing is on.
    """
    global _enabled_for, _experiment_id
    uri = tracing_uri()
    if not uri:
        return False
    if _enabled_for == uri:
        return True
    try:
        import mlflow
        import mlflow.langchain

        mlflow.set_tracking_uri(uri)
        experiment = mlflow.set_experiment(
            os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT)
        )
        mlflow.langchain.autolog()
        _experiment_id = getattr(experiment, "experiment_id", None)
    except Exception as e:  # noqa: BLE001
        logger.warning("[tracing] could not enable MLflow tracing at %s: %s", uri, e)
        return False
    _enabled_for = uri
    logger.info("[tracing] MLflow tracing enabled at %s", uri)
    return True


def experiment_id() -> str | None:
    """The MLflow experiment the traces go to (for deep links), or None when tracing is off."""
    return _experiment_id if _enabled_for is not None else None


def last_trace_id() -> str | None:
    """
    The id of the MLflow trace the current context just produced, or None when tracing is off
    (or MLflow cannot say). Never raises. The API sends it with the result so the UI can link
    the run to its trace.
    """
    if _enabled_for is None:
        return None
    try:
        import mlflow

        trace_id = mlflow.get_last_active_trace_id()
    except Exception:  # noqa: BLE001
        return None
    return str(trace_id) if trace_id else None


def reset_for_tests() -> None:
    """Forget that tracing was enabled (tests only)."""
    global _enabled_for, _experiment_id
    _enabled_for = None
    _experiment_id = None
