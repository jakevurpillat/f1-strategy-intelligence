from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from f1_strategy.config.settings import AppConfig


def json_default(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=json_default),
        encoding="utf-8",
    )
    return path


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, default=json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_output(args: list[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603


def git_commit() -> str:
    return git_output(["git", "rev-parse", "HEAD"])


def git_dirty() -> bool:
    return bool(git_output(["git", "status", "--porcelain"]))


def simulator_root(config: AppConfig) -> Path:
    path = config.simulation.output_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def simulator_run_dir(config: AppConfig, label: str) -> Path:
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{label}"
    path = simulator_root(config) / run_id
    path.mkdir(parents=True, exist_ok=False)
    (simulator_root(config) / "latest_run.txt").write_text(str(path), encoding="utf-8")
    return path


def config_hash(config: AppConfig) -> str:
    return hash_json(config.model_dump(mode="json"))
