"""Tests for the sliding-window Dataset and split helpers."""
import numpy as np
import pandas as pd
import pytest
import torch

from lstm_nl.data.dataset import LoadWindowDataset, chronological_split, _fill_short_gaps


def _hourly_df(n: int, start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    feats = pd.DataFrame(
        np.tile(np.arange(8, dtype=np.float32), (n, 1)) + np.arange(n, dtype=np.float32)[:, None],
        index=idx,
        columns=["load_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_holiday"],
    )
    return feats


def test_window_shapes():
    feats = _hourly_df(300)
    ds = LoadWindowDataset(feats, input_seq_len=168, forecast_horizon=24)
    # 300 rows - 168 - 24 + 1 windows
    assert len(ds) == 300 - 168 - 24 + 1
    x, y = ds[0]
    assert x.shape == (168, 8)
    assert y.shape == (24,)
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32


def test_window_targets_are_load_only():
    feats = _hourly_df(200)
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    x, y = ds[0]
    # y[i] should equal feats.iloc[10 + i]["load_scaled"]
    expected = feats["load_scaled"].iloc[10:15].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(y.numpy(), expected)


def test_window_input_is_all_features():
    feats = _hourly_df(50)
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    x, _ = ds[0]
    np.testing.assert_allclose(x.numpy(), feats.iloc[:10].to_numpy(dtype=np.float32))


def test_chronological_split_no_leakage():
    feats = _hourly_df(1000, start="2022-01-01")
    train, val, test = chronological_split(
        feats,
        train_end="2022-01-15",
        val_end="2022-01-25",
    )
    assert train.index.max() < pd.Timestamp("2022-01-15", tz="UTC")
    assert val.index.min() >= pd.Timestamp("2022-01-15", tz="UTC")
    assert val.index.max() < pd.Timestamp("2022-01-25", tz="UTC")
    assert test.index.min() >= pd.Timestamp("2022-01-25", tz="UTC")
    assert len(train) + len(val) + len(test) == len(feats)


def test_short_gap_is_forward_filled():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [1.0, 2.0, np.nan, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]}, index=idx)
    out = _fill_short_gaps(df, max_gap=3)
    assert out["load"].isna().sum() == 0
    # Forward-filled
    assert out["load"].iloc[2] == 2.0
    assert out["load"].iloc[3] == 2.0


def test_long_gap_stays_nan():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [1.0, np.nan, np.nan, np.nan, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0]}, index=idx)
    out = _fill_short_gaps(df, max_gap=3)
    # 4-row gap > max_gap=3 → not filled
    assert out["load"].iloc[1:5].isna().all()


def test_dataset_skips_windows_with_nans():
    feats = _hourly_df(50)
    feats.iloc[5:7] = np.nan  # corrupt a stretch
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    # Any window touching rows 5..6 must be excluded
    for i in range(len(ds)):
        x, y = ds[i]
        assert not torch.isnan(x).any()
        assert not torch.isnan(y).any()


def test_input_columns_subset_reduces_x_dim():
    feats = _hourly_df(100)
    calendar_only = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_holiday"]
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5, input_columns=calendar_only)
    x, y = ds[0]
    assert x.shape == (10, 7)  # 7 calendar features, no load_scaled
    assert y.shape == (5,)     # Y still comes from load_scaled
    assert ds.input_dim == 7
    # Verify the values are the calendar columns, not load_scaled
    expected = feats.iloc[:10][calendar_only].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(x.numpy(), expected)


def test_input_columns_default_uses_all_features():
    feats = _hourly_df(50)
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    assert ds.input_dim == 8
    assert ds.input_columns == [
        "load_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "is_holiday",
    ]


def test_input_columns_unknown_name_rejected():
    feats = _hourly_df(50)
    with pytest.raises(ValueError, match="not present in feats.columns"):
        LoadWindowDataset(feats, input_seq_len=5, forecast_horizon=3, input_columns=["not_a_feature"])


def test_input_columns_target_still_comes_from_load():
    """Even when load_scaled is excluded from input, Y must come from load_scaled."""
    feats = _hourly_df(50)
    # Drop load_scaled from input
    ds = LoadWindowDataset(
        feats, input_seq_len=10, forecast_horizon=5,
        input_columns=["hour_sin", "hour_cos"],
    )
    x, y = ds[0]
    # Y should equal feats.iloc[10:15]['load_scaled']
    expected_y = feats["load_scaled"].iloc[10:15].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(y.numpy(), expected_y)
