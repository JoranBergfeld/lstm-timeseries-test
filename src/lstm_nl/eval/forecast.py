"""Load a trained run and produce a 24h forecast from the most recent data."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lstm_nl.config import Config
from lstm_nl.data.features import Scaler, build_features
from lstm_nl.model.forecaster import LSTMForecaster


@dataclass
class Forecast:
    generated_at: pd.Timestamp  # UTC, the time we made the forecast
    target_hours: pd.DatetimeIndex  # the 24 timestamps being predicted
    predicted_mw: np.ndarray  # shape (forecast_horizon,)


def load_run(run_dir: str | Path) -> tuple[Config, Scaler, LSTMForecaster]:
    run_dir = Path(run_dir)
    cfg_dict = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg = Config(**cfg_dict)
    scaler = Scaler.from_json(run_dir / "scaler.json")
    model = LSTMForecaster(
        input_dim=8,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        forecast_horizon=cfg.forecast_horizon,
        dropout=cfg.dropout,
    )
    state = torch.load(run_dir / "checkpoint_best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return cfg, scaler, model


def forecast_next_window(
    *,
    cfg: Config,
    scaler: Scaler,
    model: LSTMForecaster,
    recent_load: pd.DataFrame,
) -> Forecast:
    """`recent_load`: DataFrame with column 'load', UTC index, AT LEAST `cfg.input_seq_len` hourly rows.

    The last `cfg.input_seq_len` rows become the input window. Returns predictions
    in original MW units for the next `cfg.forecast_horizon` hours.
    """
    if recent_load.index.tz is None:
        recent_load = recent_load.copy()
        recent_load.index = recent_load.index.tz_localize("UTC")
    if len(recent_load) < cfg.input_seq_len:
        raise ValueError(
            f"need at least {cfg.input_seq_len} hourly rows, got {len(recent_load)}"
        )

    window = recent_load.iloc[-cfg.input_seq_len :]
    feats = build_features(window, scaler=scaler)
    x = torch.from_numpy(feats.to_numpy(dtype=np.float32)).unsqueeze(0)  # (1, T, 8)
    with torch.no_grad():
        pred_scaled = model(x).squeeze(0).numpy()  # (forecast_horizon,)
    predicted_mw = pred_scaled * scaler.load_std + scaler.load_mean

    last_ts = window.index[-1]
    target = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=cfg.forecast_horizon, freq="h", tz="UTC")
    return Forecast(generated_at=last_ts, target_hours=target, predicted_mw=predicted_mw)


def forecast_to_json(f: Forecast) -> str:
    return json.dumps(
        {
            "generated_at": f.generated_at.isoformat(),
            "target_hours": [ts.isoformat() for ts in f.target_hours],
            "predicted_mw": f.predicted_mw.tolist(),
        },
        indent=2,
    )
