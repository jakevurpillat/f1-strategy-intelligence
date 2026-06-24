from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


class OpenF1Error(RuntimeError):
    """Base exception for OpenF1 ingestion failures."""


class OpenF1ResponseError(OpenF1Error):
    """Raised when OpenF1 returns an invalid response."""


class OpenF1RateLimitError(OpenF1ResponseError):
    """Raised when OpenF1 returns HTTP 429."""


class OpenF1NotFoundError(OpenF1ResponseError):
    """Raised when OpenF1 returns HTTP 404."""

    def __init__(self, endpoint: str, request_url: str) -> None:
        super().__init__(f"OpenF1 request failed for {endpoint}: HTTP 404")
        self.endpoint = endpoint
        self.request_url = request_url


class RateLimiter:
    def __init__(self, requests_per_minute: int, requests_per_second: int = 3) -> None:
        self.requests_per_minute = requests_per_minute
        self.requests_per_second = requests_per_second
        self._minute_timestamps: deque[float] = deque()
        self._second_timestamps: deque[float] = deque()

    def wait(self) -> None:
        now = time.monotonic()
        while self._minute_timestamps and now - self._minute_timestamps[0] >= 60:
            self._minute_timestamps.popleft()
        while self._second_timestamps and now - self._second_timestamps[0] >= 1:
            self._second_timestamps.popleft()

        minute_sleep = (
            60 - (now - self._minute_timestamps[0])
            if len(self._minute_timestamps) >= self.requests_per_minute
            else 0
        )
        second_sleep = (
            1 - (now - self._second_timestamps[0])
            if len(self._second_timestamps) >= self.requests_per_second
            else 0
        )
        sleep_for = max(minute_sleep, second_sleep)
        if sleep_for > 0:
            time.sleep(sleep_for)
        timestamp = time.monotonic()
        self._minute_timestamps.append(timestamp)
        self._second_timestamps.append(timestamp)


@dataclass
class OpenF1Client:
    base_url: str
    timeout_seconds: float
    requests_per_minute: int

    def __post_init__(self) -> None:
        self._client = httpx.Client(
            base_url=self.base_url.rstrip("/") + "/",
            timeout=httpx.Timeout(self.timeout_seconds, connect=self.timeout_seconds),
        )
        self._limiter = RateLimiter(self.requests_per_minute)
        self._logger = structlog.get_logger(__name__)

    def close(self) -> None:
        self._client.close()

    def build_url(self, endpoint: str, params: Mapping[str, Any]) -> str:
        request = self._client.build_request("GET", endpoint, params=params)
        return str(request.url)

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.TransportError, OpenF1RateLimitError)
        ),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def get(
        self, endpoint: str, params: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], str, int]:
        self._limiter.wait()
        url = self.build_url(endpoint, params)
        self._logger.info("openf1_request", endpoint=endpoint, url=url)
        response = self._client.get(endpoint, params=params)
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            if retry_after and retry_after.isdigit():
                time.sleep(float(retry_after))
            raise OpenF1RateLimitError(f"OpenF1 rate limit reached for {endpoint}.")
        if response.status_code == 404:
            raise OpenF1NotFoundError(endpoint, str(response.url))
        if response.status_code >= 400:
            raise OpenF1ResponseError(
                f"OpenF1 request failed for {endpoint}: HTTP {response.status_code}"
            )
        payload = response.json()
        if not isinstance(payload, list):
            raise OpenF1ResponseError(f"OpenF1 response for {endpoint} was not a JSON array.")
        if not all(isinstance(record, dict) for record in payload):
            raise OpenF1ResponseError(f"OpenF1 response for {endpoint} contains non-object rows.")
        return payload, str(response.url), response.status_code
