from datetime import date
from pathlib import Path

import pandas as pd

from lstm_nl.data.extended_calendar import compute_is_weekend, load_school_holidays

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
