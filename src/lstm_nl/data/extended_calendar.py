"""Extended calendar feature functions and NL school-holiday data loader.

All compute_* functions take a tz-aware DatetimeIndex already converted to
Europe/Amsterdam local time. The caller in features.py is responsible for the
timezone conversion.
"""
from __future__ import annotations

import json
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
