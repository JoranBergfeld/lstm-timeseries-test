"""Extended calendar feature functions and NL school-holiday data loader.

All compute_* functions take a tz-aware DatetimeIndex already converted to
Europe/Amsterdam local time. The caller in features.py is responsible for the
timezone conversion.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

_DEFAULT_SCHOOL_HOLIDAYS_PATH = Path(__file__).parent / "calendars" / "nl_school_holidays.json"


def load_school_holidays(path: Path | str | None = None) -> frozenset[date]:
    """Load NL school-holiday dates as the union of all regional schedules.

    Reads the JSON file at `path` (or the bundled default) and returns the
    frozenset of every date covered by any record. The `region` field is
    intentionally not preserved — for national grid load, the relevant signal
    is "is the school system in vacation mode anywhere", and the union
    captures exactly that.

    The JSON's `end` field is treated as exclusive (the day school resumes).
    """
    p = Path(path) if path is not None else _DEFAULT_SCHOOL_HOLIDAYS_PATH
    records = json.loads(p.read_text())
    dates: set[date] = set()
    for rec in records:
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])  # exclusive
        d = start
        while d < end:
            dates.add(d)
            d += timedelta(days=1)
    return frozenset(dates)


def compute_is_weekend(local_index: pd.DatetimeIndex) -> np.ndarray:
    """Binary 0/1 array: 1 on Saturday and Sunday (in the provided local time).

    The caller is responsible for converting to local time before calling.
    Returns int8 array of the same length as `local_index`.
    """
    dow = local_index.dayofweek.to_numpy()  # Mon=0..Sun=6
    return (dow >= 5).astype(np.int8)


def compute_hour_of_week_cyclic(local_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Cyclic (sin, cos) encoding of hour-of-week with period 168.

    hour_of_week = hour + 24 * dayofweek, where dayofweek is Mon=0..Sun=6.
    Provides "Monday 09:00" as a single unique signal rather than forcing the
    model to learn dow × hour interactions internally.

    Returns (sin_values, cos_values), each a float64 numpy array.
    """
    how = local_index.hour.to_numpy() + 24 * local_index.dayofweek.to_numpy()
    angle = 2.0 * math.pi * how / 168.0
    return np.sin(angle), np.cos(angle)


def compute_days_to_next_holiday(local_index: pd.DatetimeIndex, clip: int = 7) -> np.ndarray:
    """For each timestamp, the number of days until the next NL public holiday.

    The day itself counts as 0. Anything beyond `clip` days saturates at `clip`,
    so the feature stays on a bounded scale. Date-level: all hours of the same
    date produce the same value.

    Returns a float64 array of the same length as `local_index`.
    """
    nl_holidays = holidays.country_holidays("NL")
    # Cache lookups per unique date so we don't re-scan 24 times per day.
    unique_dates = pd.unique(local_index.date)
    cache: dict[date, float] = {}
    for d in unique_dates:
        for delta in range(clip + 1):
            if (d + timedelta(days=delta)) in nl_holidays:
                cache[d] = float(delta)
                break
        else:
            cache[d] = float(clip)
    return np.array([cache[d] for d in local_index.date], dtype=float)


def compute_is_school_holiday(
    local_index: pd.DatetimeIndex,
    school_holiday_dates: frozenset[date],
) -> np.ndarray:
    """Binary 0/1 array: 1 on dates present in the provided school-holiday set.

    The caller passes the pre-loaded set (see load_school_holidays). Separating
    loading from computation keeps this function pure and lets callers cache
    the set across multiple build_features calls (train/val/test).
    """
    return np.array(
        [1 if d in school_holiday_dates else 0 for d in local_index.date],
        dtype=np.int8,
    )
