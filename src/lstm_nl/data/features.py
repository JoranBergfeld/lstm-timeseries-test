"""Calendar / daylight / weather feature engineering for hourly NL load data.

Input DataFrame: a single column `load` (float, MW), indexed by tz-aware UTC DatetimeIndex.
Optional `weather` DataFrame: tz-aware UTC, hourly, with columns matching WEATHER_COLUMNS.

Output: a DataFrame with one of two shapes:
  - BASE_FEATURE_COLUMNS (9 cols) when called without weather
  - FEATURE_COLUMNS (14 cols) when called with weather
Both preserve canonical column order from FEATURE_COLUMNS.

All continuous features are z-score standardized (mean 0, std 1) using stats fit on
the training set only. Cyclic (sin/cos) and binary (is_holiday) features are NOT
standardized — they're already on small bounded ranges. This prevents the
optimizer being dominated by large-magnitude raw weather values (e.g. solar
radiation can hit 1000 W/m²).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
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
# `baseline_scaled` is the same-hour-of-week trailing-mean load expressed in
# z-scored space; it's always present as an input feature when build_features
# is given a baseline series. If no baseline series is passed, this column is
# filled with zeros (no-op feature) so output shape stays canonical.
BASE_FEATURE_COLUMNS: list[str] = [
    "load_scaled",
    "baseline_scaled",
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday",
    "daylight_hours",
]

# Full canonical column list (with weather). Always in this order in the output
# DataFrame; downstream code can subset by selecting columns by name.
FEATURE_COLUMNS: list[str] = BASE_FEATURE_COLUMNS + WEATHER_COLUMNS

# Extended schema: legacy columns + 5 new calendar/temporal features.
# Activated when build_features is called with extended_calendar=True.
EXTENDED_BASE_FEATURE_COLUMNS: list[str] = BASE_FEATURE_COLUMNS + [
    "is_weekend",
    "how_sin",
    "how_cos",
    "days_to_next_holiday",
    "is_school_holiday",
]
EXTENDED_FEATURE_COLUMNS: list[str] = EXTENDED_BASE_FEATURE_COLUMNS + WEATHER_COLUMNS

# Columns we standardize (mean 0, std 1, fit on training data).
# Keys are RAW input column names (what the scaler sees during fit); the load
# column is named "load" in raw form and becomes "load_scaled" after scaling.
# Cyclic and is_holiday columns are intentionally excluded — already bounded.
STANDARDIZABLE_COLUMNS: list[str] = [
    "load",
    "daylight_hours",
    "days_to_next_holiday",
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]


@dataclass
class Scaler:
    """Per-column z-score scaling stats.

    `stats` maps raw input column name → (mean, std). Apply via `transform(col, values)`.
    """

    stats: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def load_mean(self) -> float:
        return self.stats["load"][0]

    @property
    def load_std(self) -> float:
        return self.stats["load"][1]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str] | None = None) -> "Scaler":
        """Fit per-column mean/std on the given DataFrame.

        If `columns` is None, fits on every column in `df`. Otherwise only the
        named columns (must all be present). NaN values are ignored when
        computing stats. Raises if any column has no finite values or zero std.
        """
        if columns is None:
            columns = list(df.columns)
        stats: dict[str, tuple[float, float]] = {}
        for col in columns:
            if col not in df.columns:
                raise ValueError(f"column {col!r} not in DataFrame ({list(df.columns)})")
            vals = df[col].to_numpy(dtype=float)
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                raise ValueError(f"no finite values for column {col!r}")
            mean = float(vals.mean())
            std = float(vals.std(ddof=0))
            if std == 0:
                raise ValueError(f"column {col!r} has zero std; cannot standardize")
            stats[col] = (mean, std)
        return cls(stats=stats)

    def transform(self, col: str, values: np.ndarray) -> np.ndarray:
        """Apply standardization for `col`. Passthrough if no stats for `col`."""
        if col not in self.stats:
            return values
        mean, std = self.stats[col]
        return (values - mean) / std

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"stats": {k: list(v) for k, v in self.stats.items()}},
                indent=2,
                allow_nan=False,
            )
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Scaler":
        d = json.loads(Path(path).read_text())
        # Tolerate both old-format ({"load_mean": x, "load_std": y}) and new-format
        # ({"stats": {"load": [x, y], ...}}) JSON for backward compat with old runs.
        if "stats" in d:
            stats = {k: tuple(v) for k, v in d["stats"].items()}
        else:
            stats = {"load": (d["load_mean"], d["load_std"])}
        return cls(stats=stats)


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


def fit_scaler_for_training(
    train_load: pd.DataFrame,
    *,
    weather: pd.DataFrame | None = None,
    extended_calendar: bool = False,
    latitude: float = _DEFAULT_LATITUDE,
) -> Scaler:
    """Fit a Scaler on every standardizable feature derivable from the training data.

    - Always fits "load" (from train_load["load"]) and "daylight_hours" (computed
      from train_load's index in local NL time).
    - If `weather` is provided, also fits each column in WEATHER_COLUMNS.
      Only timestamps overlapping `train_load.index` contribute to the fit.
    - If extended_calendar=True, also fits "days_to_next_holiday".

    This is the recommended entry point for the training loop: pass the training
    split (raw load + raw weather) and get back a scaler ready for build_features().
    """
    if "load" not in train_load.columns:
        raise ValueError("train_load must have a 'load' column")
    if train_load.index.tz is None:
        raise ValueError("train_load index must be tz-aware")

    local = train_load.index.tz_convert("Europe/Amsterdam")
    fit_df = pd.DataFrame(
        {
            "load": train_load["load"].to_numpy(dtype=float),
            "daylight_hours": _daylight_hours(local, latitude=latitude),
        },
        index=train_load.index,
    )

    if weather is not None:
        if weather.index.tz is None:
            raise ValueError("weather index must be tz-aware")
        missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
        if missing:
            raise ValueError(f"weather DataFrame missing columns: {missing}")
        weather_aligned = weather[WEATHER_COLUMNS].reindex(train_load.index)
        for c in WEATHER_COLUMNS:
            fit_df[c] = weather_aligned[c].to_numpy(dtype=float)

    if extended_calendar:
        from lstm_nl.data.extended_calendar import compute_days_to_next_holiday
        fit_df["days_to_next_holiday"] = compute_days_to_next_holiday(local)

    columns_to_fit = [c for c in STANDARDIZABLE_COLUMNS if c in fit_df.columns]
    return Scaler.fit(fit_df, columns=columns_to_fit)


def build_features(
    df: pd.DataFrame,
    *,
    scaler: Scaler,
    weather: pd.DataFrame | None = None,
    baseline: pd.Series | None = None,
    predict_deviations: bool = False,
    extended_calendar: bool = False,
) -> pd.DataFrame:
    """Compute model-input features from hourly NL load.

    Returns one of four shapes depending on flags:
      - extended_calendar=False, weather=None  → BASE_FEATURE_COLUMNS (10 cols)
      - extended_calendar=False, weather=df    → FEATURE_COLUMNS (15 cols)
      - extended_calendar=True,  weather=None  → EXTENDED_BASE_FEATURE_COLUMNS (15 cols)
      - extended_calendar=True,  weather=df    → EXTENDED_FEATURE_COLUMNS (20 cols)

    Weather: tz-aware UTC DataFrame with WEATHER_COLUMNS, reindexed onto df's
    index — missing timestamps become NaN (Dataset windowing skips them).

    Baseline: optional same-hour-of-week trailing-mean load series (use
    lstm_nl.data.seasonal_baseline.compute_hourofweek_baseline). When provided:
      - `baseline_scaled = (baseline - load_mean) / load_std` is added as a feature.
      - If `predict_deviations=True`, `load_scaled = (load - baseline) / load_std`
        so the model's target becomes the deviation from baseline.
      - If `predict_deviations=False`, `load_scaled` is the standard z-score
        and baseline_scaled simply enriches inputs.
    When None: baseline_scaled is filled with zeros (no-op feature).

    All continuous features are standardized via `scaler`. The scaler must have
    been fit on the training split for these columns (use fit_scaler_for_training).
    """
    if df.index.tz is None:
        raise ValueError("index must be tz-aware (UTC)")
    if "load" not in df.columns:
        raise ValueError("expected a 'load' column")
    if predict_deviations and baseline is None:
        raise ValueError("predict_deviations=True requires a baseline series")

    # Use Dutch local time for calendar/holiday/daylight (people live on local time).
    local = df.index.tz_convert("Europe/Amsterdam")

    hour_sin, hour_cos = _cyclic(local.hour.to_numpy(), 24)
    dow_sin, dow_cos = _cyclic(local.dayofweek.to_numpy(), 7)
    month_sin, month_cos = _cyclic(local.month.to_numpy() - 1, 12)

    nl_holidays = holidays.country_holidays("NL")
    is_holiday = np.array([1 if d in nl_holidays else 0 for d in local.date], dtype=np.int8)

    raw_load = df["load"].to_numpy(dtype=float)
    daylight = scaler.transform("daylight_hours", _daylight_hours(local))

    if baseline is not None:
        if baseline.index.tz is None:
            raise ValueError("baseline index must be tz-aware")
        baseline_aligned = baseline.reindex(df.index).to_numpy(dtype=float)
        # baseline_scaled uses load stats so it lives on the same scale as load_scaled
        baseline_scaled = (baseline_aligned - scaler.load_mean) / scaler.load_std
        if predict_deviations:
            # Target becomes deviation from baseline (still scaled by load_std).
            # Missing-baseline rows become NaN here, which downstream Dataset
            # NaN-skip logic will exclude from training windows.
            load_scaled = (raw_load - baseline_aligned) / scaler.load_std
        else:
            load_scaled = scaler.transform("load", raw_load)
    else:
        baseline_scaled = np.zeros_like(raw_load)
        load_scaled = scaler.transform("load", raw_load)

    cols: dict[str, np.ndarray] = {
        "load_scaled": load_scaled,
        "baseline_scaled": baseline_scaled,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "is_holiday": is_holiday,
        "daylight_hours": daylight,
    }

    if extended_calendar:
        from lstm_nl.data.extended_calendar import (
            compute_days_to_next_holiday,
            compute_hour_of_week_cyclic,
            compute_is_school_holiday,
            compute_is_weekend,
            load_school_holidays,
        )
        school_dates = load_school_holidays()
        how_sin, how_cos = compute_hour_of_week_cyclic(local)
        cols["is_weekend"] = compute_is_weekend(local)
        cols["how_sin"] = how_sin
        cols["how_cos"] = how_cos
        cols["days_to_next_holiday"] = scaler.transform(
            "days_to_next_holiday",
            compute_days_to_next_holiday(local),
        )
        cols["is_school_holiday"] = compute_is_school_holiday(local, school_dates)

    if weather is not None:
        if weather.index.tz is None:
            raise ValueError("weather index must be tz-aware")
        missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
        if missing:
            raise ValueError(f"weather DataFrame missing columns: {missing}")
        weather_aligned = weather[WEATHER_COLUMNS].reindex(df.index)
        for c in WEATHER_COLUMNS:
            cols[c] = scaler.transform(c, weather_aligned[c].to_numpy(dtype=float))
        output_cols = EXTENDED_FEATURE_COLUMNS if extended_calendar else FEATURE_COLUMNS
    else:
        output_cols = EXTENDED_BASE_FEATURE_COLUMNS if extended_calendar else BASE_FEATURE_COLUMNS

    return pd.DataFrame(cols, index=df.index)[output_cols]
