import math
from datetime import date
from pathlib import Path

import pandas as pd

from lstm_nl.data.extended_calendar import compute_hour_of_week_cyclic, compute_is_weekend, load_school_holidays

FIXTURE = Path(__file__).parent / "fixtures" / "test_school_holidays.json"


def test_load_school_holidays_returns_union_of_regions():
    dates = load_school_holidays(FIXTURE)
    # Union: Aug 1 (noord), Aug 2 (noord+midden), Aug 3 (noord+midden), Aug 4 (midden)
    expected = {
        date(2024, 8, 1), date(2024, 8, 2), date(2024, 8, 3), date(2024, 8, 4),
    }
    assert dates == expected


def test_load_school_holidays_returns_frozenset():
    dates = load_school_holidays(FIXTURE)
    assert isinstance(dates, frozenset)


def test_load_school_holidays_default_path_loads_real_file():
    dates = load_school_holidays()  # default path
    assert len(dates) > 0
    # A 2024 summer break date should be present
    assert date(2024, 8, 1) in dates


def test_is_weekend_weekdays_are_zero():
    # Monday through Friday, 2024 (Apr 1 is a Monday)
    idx = pd.DatetimeIndex(pd.date_range("2024-04-01", "2024-04-05", freq="D"))
    result = compute_is_weekend(idx)
    assert result.tolist() == [0, 0, 0, 0, 0]


def test_is_weekend_saturday_and_sunday_are_one():
    # Apr 6 Sat, Apr 7 Sun
    idx = pd.DatetimeIndex(pd.date_range("2024-04-06", "2024-04-07", freq="D"))
    result = compute_is_weekend(idx)
    assert result.tolist() == [1, 1]


def test_is_weekend_hourly_resolution():
    # Sunday Apr 7 hourly: all 24 hours should be 1
    idx = pd.date_range("2024-04-07", "2024-04-07 23:00", freq="h")
    result = compute_is_weekend(idx)
    assert result.tolist() == [1] * 24


def test_hour_of_week_period_is_168():
    # Same hour-of-week one week apart → identical (sin, cos)
    idx = pd.DatetimeIndex([
        pd.Timestamp("2024-04-01 09:00"),  # Monday
        pd.Timestamp("2024-04-08 09:00"),  # Monday +7 days
    ])
    sin, cos = compute_hour_of_week_cyclic(idx)
    assert math.isclose(sin[0], sin[1], abs_tol=1e-12)
    assert math.isclose(cos[0], cos[1], abs_tol=1e-12)


def test_hour_of_week_distinct_for_different_hours():
    idx = pd.DatetimeIndex([
        pd.Timestamp("2024-04-01 09:00"),  # Monday 09:00
        pd.Timestamp("2024-04-02 09:00"),  # Tuesday 09:00
        pd.Timestamp("2024-04-01 10:00"),  # Monday 10:00
    ])
    sin, cos = compute_hour_of_week_cyclic(idx)
    # All three should have distinct (sin, cos) pairs
    pairs = list(zip(sin.tolist(), cos.tolist()))
    assert len(set(pairs)) == 3


def test_hour_of_week_monday_midnight_is_zero_angle():
    # Monday 00:00 → hour_of_week = 0 → (sin, cos) = (0, 1)
    idx = pd.DatetimeIndex([pd.Timestamp("2024-04-01 00:00")])  # Monday
    sin, cos = compute_hour_of_week_cyclic(idx)
    assert math.isclose(sin[0], 0.0, abs_tol=1e-12)
    assert math.isclose(cos[0], 1.0, abs_tol=1e-12)
