"""End-to-end smoke test: train_one_run works with extended_calendar=True."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from lstm_nl.config import Config
from lstm_nl.training.loop import train_one_run


@pytest.fixture
def tiny_load_parquet(tmp_path):
    # 2 years of hourly data — enough to span all four major holiday types and
    # several school-holiday periods, and to give train/val/test splits.
    idx = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    load = 10_000 + 1_500 * (idx.hour - 12) + 500 * (idx.dayofweek < 5).astype(int)
    df = pd.DataFrame({"load": load.astype(float)}, index=idx)
    p = tmp_path / "tiny_load.parquet"
    df.to_parquet(p)
    return p


def test_train_one_run_with_extended_calendar(tiny_load_parquet, tmp_path):
    cfg = Config(
        run_name="smoke_extended_calendar",
        seed=0,
        hidden_dim=16,
        n_layers=1,
        input_seq_len=24,
        forecast_horizon=8,
        n_epochs=2,
        batch_size=32,
        early_stopping_patience=99,  # disable for this short run
        train_end="2024-06-01",
        val_end="2024-09-01",
        extended_calendar=True,
    )
    art = train_one_run(cfg, raw_load_path=tiny_load_parquet, runs_root=tmp_path / "runs")
    # Run dir exists and contains expected artifacts
    assert (art.run_dir / "checkpoint_best.pt").exists()
    assert (art.run_dir / "scaler.json").exists()
    assert (art.run_dir / "config.yaml").exists()
    # Scaler has the new column standardized
    scaler_data = json.loads((art.run_dir / "scaler.json").read_text())
    assert "days_to_next_holiday" in scaler_data["stats"]
