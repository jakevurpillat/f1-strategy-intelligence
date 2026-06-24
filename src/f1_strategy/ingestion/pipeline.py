from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

from f1_strategy import __version__
from f1_strategy.config.endpoints import INGEST_ENDPOINTS
from f1_strategy.config.settings import AppConfig
from f1_strategy.ingestion.cache import (
    RawResponse,
    raw_response_exists,
    read_raw_response,
    write_raw_response,
)
from f1_strategy.ingestion.client import OpenF1Client, OpenF1Error, OpenF1NotFoundError
from f1_strategy.ingestion.processed import write_processed_dataset

OPTIONAL_404_ENDPOINTS = {"pit", "race_control", "starting_grid"}


class SessionDiscoveryError(OpenF1Error):
    """Raised when configured race session cannot be identified unambiguously."""


@dataclass(frozen=True)
class RaceSession:
    year: int
    meeting_key: int
    session_key: int


def _base_params(session: RaceSession) -> dict[str, int]:
    return {"session_key": session.session_key}


def _endpoint_params(endpoint: str, session: RaceSession) -> dict[str, int]:
    if endpoint == "starting_grid":
        return {"meeting_key": session.meeting_key}
    return _base_params(session)


class IngestionPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = OpenF1Client(
            base_url=str(config.openf1.api_base_url),
            timeout_seconds=config.openf1.request_timeout_seconds,
            requests_per_minute=config.openf1.requests_per_minute,
        )
        self.logger = structlog.get_logger(__name__)

    def close(self) -> None:
        self.client.close()

    def discover_session(self, *, force: bool = False) -> RaceSession:
        if self.config.race is None:
            raise SessionDiscoveryError("race configuration is required for one-race discovery.")
        meeting_params: dict[str, Any] = {"year": self.config.race.year}
        if self.config.race.meeting_key is not None:
            meeting_params["meeting_key"] = self.config.race.meeting_key
        else:
            meeting_params["meeting_name"] = self.config.race.meeting_name

        meetings = self._fetch_endpoint(
            endpoint="meetings",
            params=meeting_params,
            year=self.config.race.year,
            meeting_key=self.config.race.meeting_key or 0,
            session_key=0,
            force=force,
        ).records
        if len(meetings) != 1:
            raise SessionDiscoveryError(
                f"Expected exactly one meeting for {meeting_params}, found {len(meetings)}."
            )
        meeting_key = int(meetings[0]["meeting_key"])

        session_params = {
            "year": self.config.race.year,
            "meeting_key": meeting_key,
            "session_type": self.config.race.session_type,
        }
        sessions = self._fetch_endpoint(
            endpoint="sessions",
            params=session_params,
            year=self.config.race.year,
            meeting_key=meeting_key,
            session_key=0,
            force=force,
        ).records
        if len(sessions) != 1:
            raise SessionDiscoveryError(
                f"Expected exactly one session for {session_params}, found {len(sessions)}."
            )
        session_key = int(sessions[0]["session_key"])
        return RaceSession(
            year=self.config.race.year, meeting_key=meeting_key, session_key=session_key
        )

    def ingest(self, *, force: bool = False) -> RaceSession:
        session = self.discover_session(force=force)
        self.ingest_session(session, force=force)
        return session

    def ingest_session(self, session: RaceSession, *, force: bool = False) -> list[RawResponse]:
        meeting_params = {"meeting_key": session.meeting_key}
        session_params = {"session_key": session.session_key}
        raw_responses = [
            self._fetch_endpoint(
                endpoint="meetings",
                params=meeting_params,
                year=session.year,
                meeting_key=session.meeting_key,
                session_key=session.session_key,
                force=force,
            ),
            self._fetch_endpoint(
                endpoint="sessions",
                params=session_params,
                year=session.year,
                meeting_key=session.meeting_key,
                session_key=session.session_key,
                force=force,
            ),
        ]
        for endpoint in INGEST_ENDPOINTS:
            raw_responses.append(
                self._fetch_endpoint(
                    endpoint=endpoint,
                    params=_endpoint_params(endpoint, session),
                    year=session.year,
                    meeting_key=session.meeting_key,
                    session_key=session.session_key,
                    force=force,
                )
            )

        for response in raw_responses:
            write_processed_dataset(
                processed_dir=self.config.paths.processed_dir,
                year=session.year,
                meeting_key=session.meeting_key,
                session_key=session.session_key,
                raw_response=response,
                pipeline_version=__version__,
                force=force,
            )
        return raw_responses

    def _fetch_endpoint(
        self,
        *,
        endpoint: str,
        params: dict[str, Any],
        year: int,
        meeting_key: int,
        session_key: int,
        force: bool,
    ) -> RawResponse:
        if not force and raw_response_exists(
            raw_dir=self.config.paths.raw_dir,
            year=year,
            meeting_key=meeting_key,
            session_key=session_key,
            api_version=self.config.openf1.api_version,
            endpoint=endpoint,
            params=params,
        ):
            self.logger.info("openf1_cache_hit", endpoint=endpoint, params=params)
            return read_raw_response(
                raw_dir=self.config.paths.raw_dir,
                year=year,
                meeting_key=meeting_key,
                session_key=session_key,
                api_version=self.config.openf1.api_version,
                endpoint=endpoint,
                params=params,
            )

        try:
            records, request_url, status_code = self.client.get(endpoint, params=params)
        except OpenF1NotFoundError as error:
            if endpoint not in OPTIONAL_404_ENDPOINTS:
                raise
            self.logger.info("openf1_optional_endpoint_missing", endpoint=endpoint, params=params)
            records = []
            request_url = error.request_url
            status_code = 404
        return write_raw_response(
            raw_dir=self.config.paths.raw_dir,
            year=year,
            meeting_key=meeting_key,
            session_key=session_key,
            api_version=self.config.openf1.api_version,
            endpoint=endpoint,
            params=params,
            request_url=request_url,
            status_code=status_code,
            records=records,
            force=force,
        )


def ingest_from_config(config: AppConfig, *, force: bool = False) -> RaceSession:
    pipeline = IngestionPipeline(config)
    try:
        return pipeline.ingest(force=force)
    finally:
        pipeline.close()


def ensure_paths(config: AppConfig) -> None:
    for path in (config.paths.raw_dir, config.paths.processed_dir, config.paths.warehouse_dir):
        Path(path).mkdir(parents=True, exist_ok=True)
