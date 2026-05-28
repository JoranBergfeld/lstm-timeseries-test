"""Load a trained run, produce forecasts, and re-evaluate on test data (for ensembling)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from lstm_nl.config import Config
from lstm_nl.data.dataset import LoadWindowDataset, chronological_split, _fill_short_gaps
from lstm_nl.data.features import Scaler, build_features
from lstm_nl.data.seasonal_baseline import compute_hourofweek_baseline
from lstm_nl.eval.metrics import inverse_scale_load
from lstm_nl.model.forecaster import LSTMForecaster


@dataclass
class Forecast:
    generated_at: pd.Timestamp  # UTC, the time we made the forecast
    target_hours: pd.DatetimeIndex  # the 24 timestamps being predicted
    predicted_mw: np.ndarray  # shape (forecast_horizon,)


def _infer_input_dim(state_dict: dict) -> int:
    """Read input_dim from the first cell's W_x.weight (in_features)."""
    key = "cells.0.W_x.weight"
    if key not in state_dict:
        raise ValueError(f"checkpoint missing {key}; cannot infer input_dim")
    # nn.Linear weight is (out_features, in_features); in_features = input_dim
    return int(state_dict[key].shape[1])


def load_run(run_dir: str | Path) -> tuple[Config, Scaler, LSTMForecaster]:
    """Load config, scaler, and model. input_dim is derived from the checkpoint."""
    run_dir = Path(run_dir)
    cfg_dict = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg = Config(**cfg_dict)
    scaler = Scaler.from_json(run_dir / "scaler.json")
    state = torch.load(run_dir / "checkpoint_best.pt", weights_only=True, map_location="cpu")
    input_dim = _infer_input_dim(state)
    model = LSTMForecaster(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        forecast_horizon=cfg.forecast_horizon,
        dropout=cfg.dropout,
    )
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


@dataclass
class TestEvaluation:
    """Result of re-evaluating a trained run on its test split."""
    run_dir: str
    pred_mw: torch.Tensor       # (n_windows, forecast_horizon)
    target_mw: torch.Tensor     # (n_windows, forecast_horizon)
    window_starts: pd.DatetimeIndex  # timestamps of each window's target start


def evaluate_run_on_test_set(
    run_dir: str | Path,
    *,
    raw_load_path: str | Path,
    device: str | None = None,
) -> TestEvaluation:
    """Re-evaluate a trained run on its test split, returning predictions in MW.

    Reproduces the data pipeline from `train_one_run` exactly (split boundaries,
    weather/baseline merge, feature subset) so results are directly comparable to
    the run's stored final_metrics.json.
    """
    run_dir = Path(run_dir)
    cfg, scaler, model = load_run(run_dir)

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device_t = torch.device(device)
    model = model.to(device_t)

    # --- Reproduce data pipeline (mirrors training/loop.py) ---
    raw = pd.read_parquet(raw_load_path)
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw = _fill_short_gaps(raw, max_gap=3)
    raw = raw[raw.index >= pd.Timestamp(cfg.train_start, tz="UTC")]

    if cfg.baseline_n_weeks > 0:
        raw = raw.copy()
        raw["baseline"] = compute_hourofweek_baseline(raw["load"], n_weeks=cfg.baseline_n_weeks)

    _, _, test_raw = chronological_split(raw, train_end=cfg.train_end, val_end=cfg.val_end)

    weather_df = None
    if cfg.weather_data_path:
        weather_df = pd.read_parquet(cfg.weather_data_path)
        if weather_df.index.tz is None:
            weather_df.index = weather_df.index.tz_localize("UTC")

    bf_kwargs = dict(scaler=scaler, weather=weather_df)
    if cfg.predict_deviations:
        bf_kwargs["predict_deviations"] = True
    test_feats = build_features(test_raw, baseline=test_raw.get("baseline"), **bf_kwargs)

    test_ds = LoadWindowDataset(
        test_feats,
        input_seq_len=cfg.input_seq_len,
        forecast_horizon=cfg.forecast_horizon,
        input_columns=cfg.input_features,
    )
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # --- Inference ---
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device_t)
            preds.append(model(x).cpu())
            targets.append(y)
    pred_scaled = torch.cat(preds, dim=0)
    target_scaled = torch.cat(targets, dim=0)

    # --- baseline_mw for inverse scaling (deviation mode only) ---
    valid_starts = test_ds._valid_starts  # type: ignore[attr-defined]
    H = cfg.forecast_horizon
    baseline_mw: torch.Tensor | None = None
    if cfg.predict_deviations and "baseline" in raw.columns:
        baseline_series = raw["baseline"]
        n = len(valid_starts)
        bl = np.empty((n, H), dtype=np.float32)
        for i, start in enumerate(valid_starts):
            t0 = test_feats.index[start + cfg.input_seq_len]
            window_ts = pd.date_range(t0, periods=H, freq="h", tz="UTC")
            bl[i] = baseline_series.reindex(window_ts).to_numpy(dtype=np.float32)
        baseline_mw = torch.from_numpy(bl)

    pred_mw = inverse_scale_load(
        pred_scaled, load_mean=scaler.load_mean, load_std=scaler.load_std, baseline_mw=baseline_mw,
    )
    target_mw = inverse_scale_load(
        target_scaled, load_mean=scaler.load_mean, load_std=scaler.load_std, baseline_mw=baseline_mw,
    )

    window_starts = test_feats.index[valid_starts + cfg.input_seq_len]
    return TestEvaluation(
        run_dir=str(run_dir),
        pred_mw=pred_mw,
        target_mw=target_mw,
        window_starts=window_starts,
    )


def forecast_to_json(f: Forecast) -> str:
    return json.dumps(
        {
            "generated_at": f.generated_at.isoformat(),
            "target_hours": [ts.isoformat() for ts in f.target_hours],
            "predicted_mw": f.predicted_mw.tolist(),
        },
        indent=2,
    )
