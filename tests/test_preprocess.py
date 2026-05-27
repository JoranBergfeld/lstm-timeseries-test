"""Tests for the load-data preprocessing layer."""
import numpy as np
import pandas as pd
import pytest

from lstm_nl.data.preprocess import (
    normalize_load_df,
    combine_load_sources,
    CombineStats,
)


def _hourly_utc(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"load": values}, index=idx)


# ─── normalize_load_df ───────────────────────────────────────────

def test_normalize_passthrough_hourly_utc():
    df = _hourly_utc([100.0, 200.0, 300.0])
    out = normalize_load_df(df)
    assert out.index.tz is not None
    assert str(out.index.tz) == "UTC"
    assert list(out.columns) == ["load"]
    assert len(out) == 3


def test_normalize_renames_first_column_to_load():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({"Actual Load": [1.0, 2.0, 3.0]}, index=idx)
    out = normalize_load_df(df)
    assert list(out.columns) == ["load"]
    assert out["load"].tolist() == [1.0, 2.0, 3.0]


def test_normalize_localizes_naive_index_as_utc():
    idx = pd.date_range("2024-01-01", periods=3, freq="h")  # naive
    df = pd.DataFrame({"load": [1.0, 2.0, 3.0]}, index=idx)
    out = normalize_load_df(df)
    assert str(out.index.tz) == "UTC"


def test_normalize_converts_other_tz_to_utc():
    idx = pd.date_range("2024-01-01 00:00", periods=2, freq="h", tz="Europe/Amsterdam")
    df = pd.DataFrame({"load": [1.0, 2.0]}, index=idx)
    out = normalize_load_df(df)
    assert str(out.index.tz) == "UTC"
    # 00:00 Amsterdam in January (UTC+1) = 23:00 UTC the previous day
    assert out.index[0] == pd.Timestamp("2023-12-31 23:00", tz="UTC")


def test_normalize_resamples_15min_to_hourly():
    # 4 quarter-hour values per hour → one hourly value (mean)
    idx = pd.date_range("2024-01-01 00:00", periods=8, freq="15min", tz="UTC")
    df = pd.DataFrame({"load": [10, 20, 30, 40, 50, 60, 70, 80]}, index=idx, dtype=float)
    out = normalize_load_df(df)
    assert len(out) == 2
    assert out["load"].iloc[0] == pytest.approx(25.0)  # mean of 10,20,30,40
    assert out["load"].iloc[1] == pytest.approx(65.0)  # mean of 50,60,70,80


def test_normalize_dedups_duplicate_timestamps_keep_last():
    idx = pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 01:00"],
        tz="UTC",
    )
    df = pd.DataFrame({"load": [10.0, 99.0, 20.0]}, index=idx)
    out = normalize_load_df(df)
    assert len(out) == 2
    assert out["load"].iloc[0] == 99.0  # latest write wins


def test_normalize_sorts_index():
    idx = pd.DatetimeIndex(
        ["2024-01-01 02:00", "2024-01-01 00:00", "2024-01-01 01:00"],
        tz="UTC",
    )
    df = pd.DataFrame({"load": [3.0, 1.0, 2.0]}, index=idx)
    out = normalize_load_df(df)
    assert out["load"].tolist() == [1.0, 2.0, 3.0]


def test_normalize_empty_df_returns_empty_canonical():
    df = pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC"))
    out = normalize_load_df(df)
    assert len(out) == 0
    assert list(out.columns) == ["load"]


def test_normalize_rejects_no_columns():
    df = pd.DataFrame(index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="at least one column"):
        normalize_load_df(df)


# ─── combine_load_sources ────────────────────────────────────────

def test_combine_two_disjoint_sources_concatenates():
    a = _hourly_utc([10.0, 20.0], start="2024-01-01 00:00")
    b = _hourly_utc([30.0, 40.0], start="2024-01-01 02:00")
    out, stats = combine_load_sources([a, b], names=["a", "b"])
    assert len(out) == 4
    assert out["load"].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert stats.rows_per_source == {"a": 2, "b": 2}
    assert stats.overlap == 0
    assert stats.disagreements == 0


def test_combine_prefers_first_source_on_overlap():
    a = _hourly_utc([10.0, 20.0, 30.0], start="2024-01-01 00:00")
    b = _hourly_utc([99.0, 88.0], start="2024-01-01 01:00")  # overlaps at 01:00, 02:00
    out, stats = combine_load_sources([a, b], names=["a", "b"])
    assert len(out) == 3
    # 'a' wins for overlapping timestamps
    assert out["load"].tolist() == [10.0, 20.0, 30.0]
    assert stats.overlap == 2
    assert stats.disagreements == 2  # both differ in those 2 rows


def test_combine_falls_back_to_second_for_gaps():
    a = _hourly_utc([10.0, np.nan, 30.0], start="2024-01-01 00:00")
    b = _hourly_utc([99.0, 88.0, 77.0], start="2024-01-01 00:00")
    out, stats = combine_load_sources([a, b], names=["a", "b"])
    assert len(out) == 3
    # 'a' wins where it has values; 'b' fills the NaN
    assert out["load"].tolist() == [10.0, 88.0, 30.0]
    assert stats.overlap == 3
    # Only count disagreements where BOTH have non-NaN values that differ:
    # at index 0: 10 vs 99 → disagree
    # at index 1: NaN vs 88 → not a disagreement (a missing)
    # at index 2: 30 vs 77 → disagree
    assert stats.disagreements == 2


def test_combine_counts_overlap_correctly_with_partial_overlap():
    a = _hourly_utc([10.0, 20.0, 30.0], start="2024-01-01 00:00")
    b = _hourly_utc([30.0, 40.0, 50.0], start="2024-01-01 02:00")  # overlaps at 02:00 only
    out, stats = combine_load_sources([a, b], names=["a", "b"])
    assert stats.overlap == 1
    assert stats.disagreements == 0  # 30 == 30 at the overlapping timestamp


def test_combine_empty_sources_returns_empty():
    empty = pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC"))
    out, stats = combine_load_sources([empty, empty], names=["a", "b"])
    assert len(out) == 0
    assert stats.rows_per_source == {"a": 0, "b": 0}
    assert stats.overlap == 0


def test_combine_validates_names_length():
    a = _hourly_utc([10.0])
    with pytest.raises(ValueError, match="names"):
        combine_load_sources([a, a], names=["only_one"])


def test_combine_single_source_passes_through():
    a = _hourly_utc([10.0, 20.0])
    out, stats = combine_load_sources([a], names=["a"])
    assert out["load"].tolist() == [10.0, 20.0]
    assert stats.rows_per_source == {"a": 2}
