"""Tests for calendar features and scaler."""
import math

import numpy as np
import pandas as pd
import pytest

from lstm_nl.data.features import build_features, Scaler, FEATURE_COLUMNS


def test_feature_columns_order_and_count():
    assert FEATURE_COLUMNS == [
        "load_scaled",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "is_holiday",
    ]
    assert len(FEATURE_COLUMNS) == 8


def test_cyclic_encoding_wraps_correctly():
    # 23:00 and 00:00 Amsterdam must be 1/24 of the circle apart, same as any
    # other adjacent pair of hours — verifies the cyclic property.
    # In June, Amsterdam is UTC+2; 21:00 UTC = 23:00 AMS, 22:00 UTC = 00:00 AMS.
    idx = pd.DatetimeIndex(["2024-06-01 21:00", "2024-06-01 22:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0]}, index=idx)
    out = build_features(df, scaler=Scaler(load_mean=150.0, load_std=50.0))
    sin23, cos23 = out.iloc[0]["hour_sin"], out.iloc[0]["hour_cos"]
    sin00, cos00 = out.iloc[1]["hour_sin"], out.iloc[1]["hour_cos"]
    dot = sin23 * sin00 + cos23 * cos00
    angle = math.acos(max(-1.0, min(1.0, dot)))
    assert math.isclose(angle, 2 * math.pi / 24, abs_tol=1e-9)


def test_load_is_standardized():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    sc = Scaler(load_mean=300.0, load_std=100.0)
    out = build_features(df, scaler=sc)
    np.testing.assert_allclose(out["load_scaled"].values, [-2, -1, 0, 1, 2], atol=1e-9)


def test_holiday_flag_for_known_nl_holiday():
    # Kingsday 2024 is April 27
    idx = pd.DatetimeIndex(["2024-04-27 12:00", "2024-04-29 12:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 100.0]}, index=idx)
    out = build_features(df, scaler=Scaler(load_mean=100.0, load_std=1.0))
    assert out.loc[idx[0], "is_holiday"] == 1
    assert out.loc[idx[1], "is_holiday"] == 0


def test_scaler_fit_uses_train_only():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.arange(10.0)}, index=idx)
    sc = Scaler.fit(df.iloc[:5])  # train on first half
    assert math.isclose(sc.load_mean, 2.0)
    assert sc.load_std > 0


def test_scaler_roundtrip_json(tmp_path):
    sc = Scaler(load_mean=123.4, load_std=56.7)
    p = tmp_path / "s.json"
    sc.to_json(p)
    sc2 = Scaler.from_json(p)
    assert sc2.load_mean == 123.4
    assert sc2.load_std == 56.7


def test_scaler_fit_missing_load_column():
    df = pd.DataFrame({"foo": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="load"):
        Scaler.fit(df)


def test_scaler_fit_all_nan_load_raises():
    df = pd.DataFrame(
        {"load": [float("nan"), float("nan")]},
        index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
    )
    with pytest.raises(ValueError, match="no finite"):
        Scaler.fit(df)


def test_scaler_fit_zero_std_raises():
    df = pd.DataFrame(
        {"load": [100.0, 100.0, 100.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    with pytest.raises(ValueError, match="zero std"):
        Scaler.fit(df)
