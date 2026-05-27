"""Tests for the trailing same-hour-of-week seasonal baseline."""
import numpy as np
import pandas as pd
import pytest

from lstm_nl.data.seasonal_baseline import compute_hourofweek_baseline


def _hourly(n_hours: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n_hours, freq="h", tz="UTC")


def test_baseline_is_nan_for_first_n_weeks():
    """No history available → NaN for the first n_weeks * 168 hours."""
    n_hours = 5 * 168  # 5 weeks
    idx = _hourly(n_hours)
    load = pd.Series(np.arange(n_hours, dtype=float), index=idx, name="load")
    baseline = compute_hourofweek_baseline(load, n_weeks=4)
    # First 4 weeks * 168h have no full 4-week history
    assert baseline.iloc[: 4 * 168].isna().all()
    # First valid baseline is at index 4*168
    assert not np.isnan(baseline.iloc[4 * 168])


def test_baseline_is_mean_of_same_hour_of_week_4_weeks_back():
    """For a constant series with one anomaly, the baseline reflects the mean of 4 weeks."""
    n_hours = 6 * 168
    idx = _hourly(n_hours)
    load = pd.Series(100.0, index=idx, name="load")
    # Set the value at one specific hour to a known value
    load.iloc[4 * 168 + 50] = 500.0  # one anomaly at week-4, hour 50

    baseline = compute_hourofweek_baseline(load, n_weeks=4)
    # The baseline at position (4*168 + 50) uses values at (50, 168+50, 2*168+50, 3*168+50) — all 100
    assert baseline.iloc[4 * 168 + 50] == 100.0
    # The baseline at position (5*168 + 50) uses values at (4*168 + 50 = 500, ...others = 100)
    # = (500 + 100 + 100 + 100) / 4 = 200
    assert baseline.iloc[5 * 168 + 50] == 200.0


def test_baseline_handles_missing_values_via_partial_mean():
    """If some lookback values are NaN, take the mean of the remaining ones."""
    n_hours = 5 * 168
    idx = _hourly(n_hours)
    load = pd.Series(100.0, index=idx, name="load")
    # Knock out values at week-1 and week-3 same-hour-of-week
    load.iloc[1 * 168 + 50] = np.nan
    load.iloc[3 * 168 + 50] = np.nan
    baseline = compute_hourofweek_baseline(load, n_weeks=4, min_valid=2)
    # Position 4*168 + 50 looks back at (50, 1*168+50=NaN, 2*168+50, 3*168+50=NaN)
    # 2 valid → mean of [100, 100] = 100
    assert baseline.iloc[4 * 168 + 50] == 100.0


def test_baseline_nan_when_too_few_valid_lookbacks():
    """If fewer than min_valid lookback values exist, baseline is NaN."""
    n_hours = 5 * 168
    idx = _hourly(n_hours)
    load = pd.Series(100.0, index=idx, name="load")
    # Knock out 3 of 4 lookback weeks
    for w in [1, 2, 3]:
        load.iloc[w * 168 + 50] = np.nan
    baseline = compute_hourofweek_baseline(load, n_weeks=4, min_valid=2)
    # Only 1 valid → NaN (min_valid=2)
    assert np.isnan(baseline.iloc[4 * 168 + 50])


def test_baseline_preserves_index():
    idx = _hourly(5 * 168)
    load = pd.Series(100.0, index=idx, name="load")
    baseline = compute_hourofweek_baseline(load, n_weeks=4)
    assert (baseline.index == idx).all()
    assert str(baseline.index.tz) == "UTC"


def test_baseline_rejects_naive_index():
    naive_idx = pd.date_range("2024-01-01", periods=200, freq="h")
    load = pd.Series(100.0, index=naive_idx)
    with pytest.raises(ValueError, match="tz-aware"):
        compute_hourofweek_baseline(load, n_weeks=4)


def test_baseline_default_n_weeks_is_4():
    idx = _hourly(5 * 168)
    load = pd.Series(np.arange(5 * 168, dtype=float), index=idx)
    out = compute_hourofweek_baseline(load)
    # First valid index should be at 4*168 (4 weeks back)
    assert np.isnan(out.iloc[4 * 168 - 1])
    assert not np.isnan(out.iloc[4 * 168])


def test_baseline_with_realistic_seasonal_pattern():
    """Sanity: for a perfectly seasonal series, baseline equals the value (variance-free fit)."""
    n_weeks = 6
    n_hours = n_weeks * 168
    idx = _hourly(n_hours)
    # Sin pattern with weekly period
    t = np.arange(n_hours, dtype=float)
    load = pd.Series(1000.0 + 200 * np.sin(2 * np.pi * t / 168), index=idx)
    baseline = compute_hourofweek_baseline(load, n_weeks=4)
    # After the first 4 weeks, baseline should equal load (perfect weekly periodicity)
    np.testing.assert_allclose(
        baseline.iloc[4 * 168 :].to_numpy(),
        load.iloc[4 * 168 :].to_numpy(),
        atol=1e-9,
    )
