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


def test_stride_subsamples_valid_starts():
    feats = _hourly_df(200)
    ds_full = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    ds_stride = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5, stride=6)
    # Stride 6 ≈ 1/6 the windows
    assert len(ds_stride) == (len(ds_full) + 5) // 6
    # First window is the same (stride starts at 0)
    x_full, y_full = ds_full[0]
    x_stride, y_stride = ds_stride[0]
    np.testing.assert_allclose(x_full.numpy(), x_stride.numpy())


def test_stride_rejects_zero_and_negative():
    feats = _hourly_df(50)
    with pytest.raises(ValueError, match="stride must be >= 1"):
        LoadWindowDataset(feats, input_seq_len=5, forecast_horizon=3, stride=0)


def test_augment_default_is_deterministic():
    """augment=False (default) means repeated __getitem__ returns identical tensors."""
    feats = _hourly_df(50)
    ds = LoadWindowDataset(
        feats, input_seq_len=10, forecast_horizon=5,
        multiplicative_jitter=0.1, load_noise_std=0.1,  # ignored without augment
    )
    x1, y1 = ds[0]
    x2, y2 = ds[0]
    np.testing.assert_array_equal(x1.numpy(), x2.numpy())
    np.testing.assert_array_equal(y1.numpy(), y2.numpy())


def test_multiplicative_jitter_only_affects_load_channel():
    feats = _hourly_df(50)
    np.random.seed(0)
    ds = LoadWindowDataset(
        feats, input_seq_len=10, forecast_horizon=5,
        augment=True, multiplicative_jitter=0.1,
    )
    # load_scaled is column 0 in _hourly_df
    x, y = ds[0]
    expected = feats.iloc[:10].to_numpy(dtype=np.float32)
    # Load channel (col 0) is scaled by some factor; other 7 cols are unchanged
    for col_idx in range(1, 8):
        np.testing.assert_allclose(x.numpy()[:, col_idx], expected[:, col_idx])
    # Load channel differs from raw
    assert not np.allclose(x.numpy()[:, 0], expected[:, 0])
    # Recover the multiplicative factor from a non-zero row (load_scaled at row 0 is 0)
    factor = x.numpy()[5, 0] / expected[5, 0]
    expected_y = feats["load_scaled"].iloc[10:15].to_numpy(dtype=np.float32) * factor
    np.testing.assert_allclose(y.numpy(), expected_y, rtol=1e-5)


def test_load_noise_std_only_affects_input_not_target():
    feats = _hourly_df(50)
    np.random.seed(0)
    ds = LoadWindowDataset(
        feats, input_seq_len=10, forecast_horizon=5,
        augment=True, load_noise_std=0.5,
    )
    x, y = ds[0]
    expected_x = feats.iloc[:10].to_numpy(dtype=np.float32)
    # Load input channel changed; target unchanged
    assert not np.allclose(x.numpy()[:, 0], expected_x[:, 0])
    expected_y = feats["load_scaled"].iloc[10:15].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(y.numpy(), expected_y)


def test_augment_no_op_when_load_not_in_input_columns():
    """If load_scaled isn't an input feature, jitter and noise are silently skipped."""
    feats = _hourly_df(50)
    ds = LoadWindowDataset(
        feats, input_seq_len=10, forecast_horizon=5,
        input_columns=["hour_sin", "hour_cos"],
        augment=True, multiplicative_jitter=0.5, load_noise_std=0.5,
    )
    # Inputs are deterministic (no load channel to perturb)
    x1, _ = ds[0]
    x2, _ = ds[0]
    np.testing.assert_array_equal(x1.numpy(), x2.numpy())
