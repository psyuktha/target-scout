# Abstract base class for all evidence collector agents.
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Any, Generic, TypeVar

import httpx

from .schemas import EvidenceItem

T = TypeVar("T", bound=EvidenceItem)

logger = logging.getLogger(__name__)


class BaseAgent(ABC, Generic[T]):
    """
    Abstract base class for all evidence collector agents.
    """
    name: str = "base_agent"
    BASE_URL: str = ""

    def __init__(
        self,
        api_key:     str | None = None,
        timeout:     float = 30.0,
        max_retries: int   = 3,
    ):
        """
        Args:
            api_key:     Optional API key. If set, sent as Bearer token in every request.
            timeout:     Seconds to wait for each request before timing out.
            max_retries: Number of retry attempts on transient failures.
                         Retries use exponential backoff (1s, 2s, 4s).
        """
        self.api_key     = api_key
        self.timeout     = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> BaseAgent[T]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers=headers,
            timeout=self.timeout,
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _http(self) -> httpx.AsyncClient:
        """The open client; requests must run inside `async with agent:`."""
        if self._client is None:
            raise RuntimeError(f"[{self.name}] HTTP client not open; use `async with agent:`")
        return self._client

    # ── Abstract method — every subclass MUST implement this ─────────────────

    @abstractmethod
    async def collect(self, target_symbol: str, **kwargs: Any) -> T | None:
        """
        Fetch evidence for a gene from this agent's data source.

        This is the only method every subclass is required to implement.
        The orchestrator calls collect() on each agent in parallel.

        Args:
            target_symbol: Gene name, e.g. "BRCA1"
            **kwargs:       Any extra arguments the specific agent needs.
                            e.g. OpenTargetsAgent needs ensembl_id="ENSG..."

        Returns:
            An EvidenceItem subclass (T) if data was found.
            None if no data found or the request failed.
            NEVER raises an exception — always returns None on failure.
            (Exceptions would crash the orchestrator's parallel gather.)

        Implementation contract:
            1. Must normalize all scores to [0.0, 1.0] using self.clamp()
            2. Must store the original un-normalized value in raw_value
            3. Must return None (not raise) on any error
            4. Must log errors with logger.error() for debugging
        """
        ...

    async def _get(self, url: str, **kwargs: Any) -> dict[str, Any]:
        """
        Make a GET request with automatic retry on transient failures.

        Args:
            url:     Path to request (relative to BASE_URL)
            **kwargs: Passed directly to httpx — use params= for query strings.
                      e.g. await self._get("/search", params={"q": "BRCA1"})

        Returns:
            Parsed JSON response as a dict.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
            httpx.HTTPStatusError: On 4xx errors (not retried — our fault).
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = await self._http().get(url, **kwargs)
                response.raise_for_status()
                result: dict[str, Any] = response.json()
                return result

            except httpx.HTTPStatusError as e:
                status = e.response.status_code

                if status == 429:
                    wait = 2 ** attempt
                    logger.warning(
                        f"[{self.name}] Rate limited (429). "
                        f"Waiting {wait}s before retry {attempt + 1}/{self.max_retries}..."
                    )
                    await asyncio.sleep(wait)
                    last_error = e

                elif status >= 500:
                    wait = 2 ** attempt
                    logger.warning(
                        f"[{self.name}] Server error {status}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                    )
                    await asyncio.sleep(wait)
                    last_error = e

                else:
                    logger.error(f"[{self.name}] HTTP {status}: {e}")
                    raise

            except httpx.TimeoutException:
                wait = 2 ** attempt
                logger.warning(
                    f"[{self.name}] Request timed out. "
                    f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                )
                await asyncio.sleep(wait)
                last_error = Exception("Request timed out")

            except httpx.RequestError as e:
                wait = 2 ** attempt
                logger.warning(
                    f"[{self.name}] Network error: {e}. "
                    f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                )
                await asyncio.sleep(wait)
                last_error = e

        raise RuntimeError(
            f"[{self.name}] All {self.max_retries} attempts failed. "
            f"Last error: {last_error}"
        )

    async def _post(
        self, url: str, payload: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """
        Make a POST request with automatic retry.

        Same retry logic as _get. Used by GraphQL APIs (Open Targets, PHAROS)
        which always use POST with a JSON body.

        Args:
            url:     Path to request (relative to BASE_URL)
            payload: Dict to send as JSON body.
            **kwargs: Additional httpx arguments.

        Returns:
            Parsed JSON response as a dict.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = await self._http().post(url, json=payload, **kwargs)
                response.raise_for_status()
                result: dict[str, Any] = response.json()
                return result

            except httpx.HTTPStatusError as e:
                status = e.response.status_code

                if status in (429, 500, 502, 503, 504):
                    wait = 2 ** attempt
                    logger.warning(
                        f"[{self.name}] HTTP {status}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                    )
                    await asyncio.sleep(wait)
                    last_error = e
                else:
                    logger.error(f"[{self.name}] HTTP {status}: {e}")
                    raise

            except httpx.TimeoutException:
                wait = 2 ** attempt
                logger.warning(
                    f"[{self.name}] POST timed out. "
                    f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                )
                await asyncio.sleep(wait)
                last_error = Exception("POST timed out")

            except httpx.RequestError as e:
                wait = 2 ** attempt
                logger.warning(
                    f"[{self.name}] Network error: {e}. "
                    f"Retry {attempt + 1}/{self.max_retries} in {wait}s..."
                )
                await asyncio.sleep(wait)
                last_error = e

        raise RuntimeError(
            f"[{self.name}] All {self.max_retries} POST attempts failed. "
            f"Last error: {last_error}"
        )


    @staticmethod
    def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
        """
        Clamp a value to [lo, hi] range. Default range is [0.0, 1.0].

        Used to ensure scores never fall outside the valid range due to
        floating point arithmetic or edge cases in normalization formulas.

        Examples:
            clamp(1.5)        → 1.0   (too high, capped)
            clamp(-0.3)       → 0.0   (too low, floored)
            clamp(0.742)      → 0.742 (in range, unchanged)
            clamp(0.9 + 0.15) → 1.0   (breadth bonus overflow, capped)
        """
        return max(lo, min(hi, value))
