"""Calendar feature engineering and scaling for hourly NL load data.

Input DataFrame: a single column `load` (float, MW), indexed by tz-aware UTC DatetimeIndex.
Output DataFrame: the 8 columns in FEATURE_COLUMNS, same index.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd


FEATURE_COLUMNS: list[str] = [
    "load_scaled",
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday",
]


@dataclass
class Scaler:
    """Per-feature scaling stats. Only `load` is standardized."""

    load_mean: float
    load_std: float

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Scaler":
        if "load" not in df.columns:
            raise ValueError("expected a 'load' column")
        load = df["load"].to_numpy(dtype=float)
        load = load[~np.isnan(load)]
        if load.size == 0:
            raise ValueError("no finite load values to fit scaler on")
        mean = float(load.mean())
        std = float(load.std(ddof=0))
        if std == 0:
            raise ValueError("load has zero std; cannot standardize")
        return cls(load_mean=mean, load_std=std)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"load_mean": self.load_mean, "load_std": self.load_std},
                indent=2,
                allow_nan=False,
            )
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Scaler":
        d = json.loads(Path(path).read_text())
        return cls(load_mean=d["load_mean"], load_std=d["load_std"])


def _cyclic(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * math.pi * values / period
    return np.sin(angle), np.cos(angle)


def build_features(df: pd.DataFrame, *, scaler: Scaler) -> pd.DataFrame:
    """Compute the 8 model-input features from a (UTC) hourly load DataFrame."""
    if df.index.tz is None:
        raise ValueError("index must be tz-aware (UTC)")
    if "load" not in df.columns:
        raise ValueError("expected a 'load' column")

    # Use Dutch local time for calendar/holiday features (people live on local time)
    local = df.index.tz_convert("Europe/Amsterdam")

    hour_sin, hour_cos = _cyclic(local.hour.to_numpy(), 24)
    dow_sin, dow_cos = _cyclic(local.dayofweek.to_numpy(), 7)
    # Months are 1..12; subtract 1 so January maps to angle 0
    month_sin, month_cos = _cyclic(local.month.to_numpy() - 1, 12)

    nl_holidays = holidays.country_holidays("NL")
    is_holiday = np.array([1 if d in nl_holidays else 0 for d in local.date], dtype=np.int8)

    load_scaled = (df["load"].to_numpy(dtype=float) - scaler.load_mean) / scaler.load_std

    out = pd.DataFrame(
        {
            "load_scaled": load_scaled,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "is_holiday": is_holiday,
        },
        index=df.index,
    )
    return out[FEATURE_COLUMNS]  # enforce column order
