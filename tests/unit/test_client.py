from __future__ import annotations

from typing import Any

import httpx
import pytest

from f1_strategy.ingestion.cache import request_fingerprint
from f1_strategy.ingestion.client import OpenF1Client, OpenF1RateLimitError, RateLimiter


def test_query_construction_sorts_parameters_for_fingerprint() -> None:
    left = request_fingerprint("v1", "laps", {"session_key": 9165, "driver_number": 55})
    right = request_fingerprint("v1", "laps", {"driver_number": 55, "session_key": 9165})
    different = request_fingerprint("v1", "laps", {"session_key": 9165, "driver_number": 4})
    assert left == right
    assert left != different


def test_build_url_keeps_query_parameters() -> None:
    client = OpenF1Client("https://api.openf1.org/v1", 5, 30)
    try:
        url = client.build_url("laps", {"session_key": 9165, "driver_number": 55})
    finally:
        client.close()
    assert url.startswith("https://api.openf1.org/v1/laps?")
    assert "session_key=9165" in url
    assert "driver_number=55" in url


def test_rate_limiter_sleeps_after_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateLimiter(requests_per_minute=2)
    times = iter([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    sleeps: list[float] = []
    monkeypatch.setattr("time.monotonic", lambda: next(times))
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert sleeps == [58.0]


def test_client_retries_transport_errors(
    monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config
) -> None:
    attempts = {"count": 0}

    def fake_get(self: httpx.Client, endpoint: str, params: dict[str, Any]) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.TransportError("temporary")
        request = httpx.Request("GET", f"https://api.openf1.org/v1/{endpoint}")
        return httpx.Response(200, json=[], request=request)

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    monkeypatch.setattr("f1_strategy.ingestion.client.RateLimiter.wait", lambda self: None)
    client = OpenF1Client("https://api.openf1.org/v1", 5, 30)
    try:
        records, _, status = client.get("laps", {"session_key": 9165})
    finally:
        client.close()
    assert records == []
    assert status == 200
    assert attempts["count"] == 3
    assert pytestconfig is not None


def test_client_retry_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def fake_get(self: httpx.Client, endpoint: str, params: dict[str, Any]) -> httpx.Response:
        attempts["count"] += 1
        request = httpx.Request("GET", f"https://api.openf1.org/v1/{endpoint}")
        return httpx.Response(429, json={"error": "rate limited"}, request=request)

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    monkeypatch.setattr("f1_strategy.ingestion.client.RateLimiter.wait", lambda self: None)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    client = OpenF1Client("https://api.openf1.org/v1", 5, 30)
    try:
        with pytest.raises(OpenF1RateLimitError):
            client.get("laps", {"session_key": 9165})
    finally:
        client.close()
    assert attempts["count"] == 3
