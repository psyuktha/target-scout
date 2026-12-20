"""Progress events and LLM access for graph nodes, both passed through `config["configurable"]`.

Keeping these out of the pipeline state means nodes stay pure functions of (state, config) and
can be tested with a plain callback and a scripted LLM.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from .llm import LLM

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# emit(event_name, data), e.g. emit("step_start", {"step": "collect", "round": 1})
Emit = Callable[[str, dict[str, Any]], None]


def _configurable(config: RunnableConfig | None) -> dict[str, Any]:
    return dict((config or {}).get("configurable") or {})


def emit(config: RunnableConfig | None, event: str, data: dict[str, Any]) -> None:
    """Send a progress event if a callback was supplied. A broken listener never fails a run."""
    callback: Emit | None = _configurable(config).get("emit")
    if callback is None:
        return
    try:
        callback(event, data)
    except Exception:  # noqa: BLE001
        logger.exception("[emit] callback raised for event %r", event)


@contextmanager
def step(config: RunnableConfig | None, name: str, round_: int = 1) -> Iterator[dict[str, str]]:
    """Emit step_start / step_end (with duration) around a node body."""
    emit(config, "step_start", {"step": name, "round": round_})
    started = time.perf_counter()
    info = {"summary": ""}
    yield info
    emit(
        config,
        "step_end",
        {
            "step": name,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "summary": info["summary"],
        },
    )


def get_llm(config: RunnableConfig | None) -> LLM | None:
    """The LLM client for this run, or None (not configured / unavailable)."""
    client: LLM | None = _configurable(config).get("llm")
    return client


async def ask(
    client: LLM, schema: type[T], messages: Sequence[BaseMessage], *, label: str
) -> T | None:
    """
    Call the LLM; any failure yields None so the caller falls back. The shipped client already
    returns None rather than raising, but a graph node must survive any LLM implementation.
    """
    try:
        return await client.structured(schema, messages, label=label)
    except Exception:  # noqa: BLE001
        logger.exception("[llm] %s call raised; treating as a failure", label)
        return None

