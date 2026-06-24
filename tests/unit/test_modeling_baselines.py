from __future__ import annotations

import pandas as pd

from f1_strategy.config.settings import AppConfig
from f1_strategy.modeling.baselines import assign_splits


def test_assign_splits_uses_chronological_session_groups(tmp_path) -> None:
    config = AppConfig.model_validate(
        {
            "corpus": {
                "seasons": [2023],
                "session_type": "Race",
                "split_train_fraction": 0.5,
                "split_validation_fraction": 0.25,
                "min_train_sessions": 2,
                "min_validation_sessions": 2,
                "min_test_sessions": 2,
            },
            "openf1": {"api_base_url": "https://api.openf1.org/v1"},
            "paths": {
                "raw_dir": tmp_path / "raw",
                "processed_dir": tmp_path / "processed",
                "warehouse_dir": tmp_path / "warehouse",
            },
        }
    )
    frame = pd.DataFrame(
        {
            "session_key": [10, 20, 30, 40, 50, 60, 70, 80],
            "feature_cutoff_timestamp": pd.date_range("2023-01-01", periods=8, freq="7D", tz="UTC"),
        }
    )

    split = assign_splits(config, frame)

    assert split.loc[split["split"] == "train", "session_key"].tolist() == [10, 20, 30, 40]
    assert split.loc[split["split"] == "validation", "session_key"].tolist() == [50, 60]
    assert split.loc[split["split"] == "test", "session_key"].tolist() == [70, 80]
