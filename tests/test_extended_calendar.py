from datetime import date
from pathlib import Path

from lstm_nl.data.extended_calendar import load_school_holidays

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
