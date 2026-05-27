"""End-to-end smoke test for train_one_run.

Uses synthetic data so the test runs in seconds, but exercises every real
component: features → dataset → forecaster → optimizer → loop → artifacts.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lstm_nl.config import Config
from lstm_nl.training.loop import _autodetect_device, train_one_run


def _synthetic_load(n: int) -> pd.DataFrame:
    """Generate a deterministic sinusoidal hourly 'load' series with daily + weekly periodicity."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    t = np.arange(n, dtype=np.float64)
    daily = 200 * np.sin(2 * math.pi * t / 24)
    weekly = 100 * np.sin(2 * math.pi * t / (24 * 7))
    noise = np.random.default_rng(0).normal(0, 20, n)
    load = 1500 + daily + weekly + noise
    return pd.DataFrame({"load": load}, index=idx)


def test_train_one_run_end_to_end(tmp_path: Path):
    # 1000 hours ≈ 41 days → enough for ~800 windows
    df = _synthetic_load(1000)
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    cfg = Config(
        run_name="smoke",
        hidden_dim=16,
        n_layers=1,
        input_seq_len=48,
        forecast_horizon=12,
        n_epochs=2,
        batch_size=32,
        early_stopping_patience=5,
        train_end="2024-01-25",
        val_end="2024-02-05",
    )

    art = train_one_run(cfg, raw_load_path=raw_path, runs_root=tmp_path / "runs")
    rd = art.run_dir
    assert rd.exists()
    assert (rd / "config.yaml").exists()
    assert (rd / "metrics.jsonl").exists()
    assert (rd / "checkpoint_best.pt").exists()
    assert (rd / "scaler.json").exists()
    assert (rd / "final_metrics.json").exists()
    assert (rd / "sample_forecasts.parquet").exists()
    # Sanity: at least one epoch recorded
    epochs = (rd / "metrics.jsonl").read_text().strip().split("\n")
    assert len(epochs) >= 1


def test_autodetect_device_returns_known_backend():
    assert _autodetect_device() in {"cuda", "mps", "cpu"}


def test_autodetect_device_prefers_cuda(monkeypatch):
    import torch as _torch

    monkeypatch.setattr(_torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_torch.backends.mps, "is_available", lambda: True)
    assert _autodetect_device() == "cuda"


def test_autodetect_device_falls_back_to_mps_then_cpu(monkeypatch):
    import torch as _torch

    monkeypatch.setattr(_torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(_torch.backends.mps, "is_available", lambda: True)
    assert _autodetect_device() == "mps"

    monkeypatch.setattr(_torch.backends.mps, "is_available", lambda: False)
    assert _autodetect_device() == "cpu"
