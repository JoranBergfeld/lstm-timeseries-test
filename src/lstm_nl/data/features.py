"""Calendar / daylight / weather feature engineering for hourly NL load data.

Input DataFrame: a single column `load` (float, MW), indexed by tz-aware UTC DatetimeIndex.
Optional `weather` DataFrame: tz-aware UTC, hourly, with columns matching WEATHER_COLUMNS.

Output: a DataFrame with one of two shapes:
  - BASE_FEATURE_COLUMNS (9 cols) when called without weather
  - FEATURE_COLUMNS (14 cols) when called with weather
Both preserve canonical column order from FEATURE_COLUMNS.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

# Reference latitude for NL daylight computation (De Bilt area, central NL).
_DEFAULT_LATITUDE = 52.1

# Weather columns (kept in sync with lstm_nl.data.openmeteo.WEATHER_COLUMNS).
WEATHER_COLUMNS: list[str] = [
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]

# Features built without external data (calendar + daylight + load).
BASE_FEATURE_COLUMNS: list[str] = [
    "load_scaled",
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday",
    "daylight_hours",
]

# Full canonical column list (with weather). Always in this order in the output
# DataFrame; downstream code can subset by selecting columns by name.
FEATURE_COLUMNS: list[str] = BASE_FEATURE_COLUMNS + WEATHER_COLUMNS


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


def _daylight_hours(local_index: pd.DatetimeIndex, latitude: float = _DEFAULT_LATITUDE) -> np.ndarray:
    """Daylight hours per timestamp using a standard astronomical approximation.

    Latitude defaults to De Bilt (~52.1°N), central NL. Result is the same value
    for every hour of the same calendar day (daylight duration is a daily quantity).
    Accuracy is within a few minutes — plenty for a feature signal.
    """
    doy = local_index.dayofyear.to_numpy(dtype=float)
    lat_rad = math.radians(latitude)
    # Solar declination angle (radians). Standard approximation.
    declination = math.radians(23.45) * np.sin(2.0 * math.pi * (doy - 81.0) / 365.0)
    cos_h = -np.tan(lat_rad) * np.tan(declination)
    # Clip handles polar day/night (irrelevant for NL but harmless).
    cos_h = np.clip(cos_h, -1.0, 1.0)
    hour_angle = np.arccos(cos_h)  # radians, half the daylight arc
    return 2.0 * hour_angle * 12.0 / math.pi  # convert to hours


def build_features(
    df: pd.DataFrame,
    *,
    scaler: Scaler,
    weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute model-input features from hourly NL load.

    Returns BASE_FEATURE_COLUMNS (9 cols) when weather is None,
    FEATURE_COLUMNS (14 cols) when weather is provided.

    The weather DataFrame must have a tz-aware index (UTC) and contain all
    columns in WEATHER_COLUMNS. It is reindexed onto `df`'s index — missing
    timestamps become NaN, which downstream Dataset windowing will skip.
    """
    if df.index.tz is None:
        raise ValueError("index must be tz-aware (UTC)")
    if "load" not in df.columns:
        raise ValueError("expected a 'load' column")

    # Use Dutch local time for calendar/holiday/daylight (people live on local time).
    local = df.index.tz_convert("Europe/Amsterdam")

    hour_sin, hour_cos = _cyclic(local.hour.to_numpy(), 24)
    dow_sin, dow_cos = _cyclic(local.dayofweek.to_numpy(), 7)
    month_sin, month_cos = _cyclic(local.month.to_numpy() - 1, 12)

    nl_holidays = holidays.country_holidays("NL")
    is_holiday = np.array([1 if d in nl_holidays else 0 for d in local.date], dtype=np.int8)

    load_scaled = (df["load"].to_numpy(dtype=float) - scaler.load_mean) / scaler.load_std
    daylight = _daylight_hours(local)

    cols: dict[str, np.ndarray] = {
        "load_scaled": load_scaled,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "is_holiday": is_holiday,
        "daylight_hours": daylight,
    }

    if weather is not None:
        if weather.index.tz is None:
            raise ValueError("weather index must be tz-aware")
        missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
        if missing:
            raise ValueError(f"weather DataFrame missing columns: {missing}")
        # Align to load index. Missing timestamps become NaN; the Dataset will skip them.
        weather_aligned = weather[WEATHER_COLUMNS].reindex(df.index)
        for c in WEATHER_COLUMNS:
            cols[c] = weather_aligned[c].to_numpy(dtype=float)
        output_cols = FEATURE_COLUMNS
    else:
        output_cols = BASE_FEATURE_COLUMNS

    return pd.DataFrame(cols, index=df.index)[output_cols]
