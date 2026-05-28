"""Tests for calendar features and scaler."""
import math

import numpy as np
import pandas as pd
import pytest

from lstm_nl.data.features import (
    BASE_FEATURE_COLUMNS,
    EXTENDED_BASE_FEATURE_COLUMNS,
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    STANDARDIZABLE_COLUMNS,
    WEATHER_COLUMNS,
    Scaler,
    build_features,
)


def test_base_feature_columns_order_and_count():
    assert BASE_FEATURE_COLUMNS == [
        "load_scaled",
        "baseline_scaled",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "is_holiday",
        "daylight_hours",
    ]
    assert len(BASE_FEATURE_COLUMNS) == 10


def test_full_feature_columns_includes_weather():
    assert FEATURE_COLUMNS == BASE_FEATURE_COLUMNS + WEATHER_COLUMNS
    assert len(FEATURE_COLUMNS) == 15
    assert WEATHER_COLUMNS == [
        "temperature_2m",
        "shortwave_radiation",
        "cloud_cover",
        "wind_speed_10m",
        "precipitation",
    ]


def test_build_features_without_weather_returns_base():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc)
    assert list(out.columns) == BASE_FEATURE_COLUMNS
    # daylight_hours for early January in NL should be 7-9 hours
    dh = out["daylight_hours"].iloc[0]
    assert 7.0 < dh < 9.0


def test_build_features_with_weather_returns_full():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    weather = pd.DataFrame(
        {c: [1.0, 2.0, 3.0, 4.0, 5.0] for c in WEATHER_COLUMNS}, index=idx
    )
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc, weather=weather)
    assert list(out.columns) == FEATURE_COLUMNS
    assert out["temperature_2m"].iloc[2] == 3.0


def test_build_features_weather_missing_columns_raises():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0, 300.0]}, index=idx)
    weather = pd.DataFrame({"temperature_2m": [10.0, 11.0, 12.0]}, index=idx)
    sc = Scaler(stats={"load": (200.0, 100.0)})
    with pytest.raises(ValueError, match="missing columns"):
        build_features(df, scaler=sc, weather=weather)


def test_build_features_weather_misaligned_index_fills_nan():
    """When weather doesn't cover all load timestamps, missing rows are NaN."""
    load_idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    weather_idx = pd.date_range("2024-01-01 02:00", periods=2, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100.0] * 5}, index=load_idx)
    weather = pd.DataFrame({c: [1.0, 2.0] for c in WEATHER_COLUMNS}, index=weather_idx)
    sc = Scaler(stats={"load": (100.0, 1.0)})
    out = build_features(df, scaler=sc, weather=weather)
    # Rows 0, 1, 4 should have NaN weather; rows 2, 3 should have values
    assert out["temperature_2m"].isna().tolist() == [True, True, False, False, True]


def test_daylight_hours_is_per_local_day_constant():
    """Daylight is a daily quantity (in local time); two hours of the same local day share it."""
    # Both are within local NL day 2024-06-21 (CEST = UTC+2 → 06:00 and 16:00 AMS)
    idx = pd.DatetimeIndex(["2024-06-21 04:00", "2024-06-21 14:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 100.0]}, index=idx)
    sc = Scaler(stats={"load": (100.0, 1.0)})
    out = build_features(df, scaler=sc)
    dh = out["daylight_hours"].to_numpy()
    assert dh[0] == dh[1]
    # Summer solstice in NL: ~16-17 hours
    assert 16.0 < dh[0] < 17.5


def test_daylight_hours_winter_vs_summer_differ():
    idx = pd.DatetimeIndex(["2024-06-21 12:00", "2024-12-21 12:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 100.0]}, index=idx)
    sc = Scaler(stats={"load": (100.0, 1.0)})
    out = build_features(df, scaler=sc)
    summer = out["daylight_hours"].iloc[0]
    winter = out["daylight_hours"].iloc[1]
    assert summer - winter > 7.5  # NL difference is ~9 hours


def test_cyclic_encoding_wraps_correctly():
    # 23:00 and 00:00 Amsterdam must be 1/24 of the circle apart, same as any
    # other adjacent pair of hours — verifies the cyclic property.
    # In June, Amsterdam is UTC+2; 21:00 UTC = 23:00 AMS, 22:00 UTC = 00:00 AMS.
    idx = pd.DatetimeIndex(["2024-06-01 21:00", "2024-06-01 22:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0]}, index=idx)
    out = build_features(df, scaler=Scaler(stats={"load": (150.0, 50.0)}))
    sin23, cos23 = out.iloc[0]["hour_sin"], out.iloc[0]["hour_cos"]
    sin00, cos00 = out.iloc[1]["hour_sin"], out.iloc[1]["hour_cos"]
    dot = sin23 * sin00 + cos23 * cos00
    angle = math.acos(max(-1.0, min(1.0, dot)))
    assert math.isclose(angle, 2 * math.pi / 24, abs_tol=1e-9)


def test_load_is_standardized():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc)
    np.testing.assert_allclose(out["load_scaled"].values, [-2, -1, 0, 1, 2], atol=1e-9)


def test_holiday_flag_for_known_nl_holiday():
    # Kingsday 2024 is April 27
    idx = pd.DatetimeIndex(["2024-04-27 12:00", "2024-04-29 12:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 100.0]}, index=idx)
    out = build_features(df, scaler=Scaler(stats={"load": (100.0, 1.0)}))
    assert out.loc[idx[0], "is_holiday"] == 1
    assert out.loc[idx[1], "is_holiday"] == 0


def test_scaler_fit_uses_train_only():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.arange(10.0)}, index=idx)
    sc = Scaler.fit(df.iloc[:5])  # train on first half
    assert math.isclose(sc.load_mean, 2.0)
    assert sc.load_std > 0


def test_scaler_roundtrip_json(tmp_path):
    sc = Scaler(stats={"load": (123.4, 56.7)})
    p = tmp_path / "s.json"
    sc.to_json(p)
    sc2 = Scaler.from_json(p)
    assert sc2.load_mean == 123.4
    assert sc2.load_std == 56.7


def test_scaler_fit_missing_column_raises():
    """When asked to fit a column not in the DataFrame, raise clearly."""
    df = pd.DataFrame({"foo": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="not in DataFrame"):
        Scaler.fit(df, columns=["load"])


def test_scaler_fit_multi_column():
    df = pd.DataFrame(
        {"load": [100.0, 200.0, 300.0], "temperature_2m": [5.0, 10.0, 15.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    sc = Scaler.fit(df)
    assert "load" in sc.stats
    assert "temperature_2m" in sc.stats
    assert math.isclose(sc.stats["load"][0], 200.0)
    assert math.isclose(sc.stats["temperature_2m"][0], 10.0)


def test_scaler_transform_passthrough_unknown_column():
    """Columns the scaler doesn't know about are passed through unchanged."""
    sc = Scaler(stats={"load": (100.0, 50.0)})
    vals = np.array([1.0, 2.0, 3.0])
    out = sc.transform("unknown_col", vals)
    np.testing.assert_array_equal(out, vals)


def test_fit_scaler_for_training_includes_load_and_daylight():
    from lstm_nl.data.features import fit_scaler_for_training

    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.linspace(8000, 12000, 48)}, index=idx)
    sc = fit_scaler_for_training(df)
    assert "load" in sc.stats
    assert "daylight_hours" in sc.stats
    # No weather → no weather columns
    assert "temperature_2m" not in sc.stats


def test_fit_scaler_for_training_includes_weather_when_provided():
    from lstm_nl.data.features import fit_scaler_for_training

    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.linspace(8000, 12000, 48)}, index=idx)
    weather = pd.DataFrame(
        {
            "temperature_2m": np.linspace(0, 10, 48),
            "shortwave_radiation": np.linspace(0, 500, 48),
            "cloud_cover": np.linspace(20, 80, 48),
            "wind_speed_10m": np.linspace(5, 20, 48),
            "precipitation": np.linspace(0, 2, 48),
        },
        index=idx,
    )
    sc = fit_scaler_for_training(df, weather=weather)
    for col in ["load", "daylight_hours", "temperature_2m", "shortwave_radiation",
                "cloud_cover", "wind_speed_10m", "precipitation"]:
        assert col in sc.stats, f"missing stat for {col}"


def test_build_features_baseline_scaled_is_zero_when_no_baseline_provided():
    """When baseline series is None, baseline_scaled column is filled with zeros."""
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc)
    assert "baseline_scaled" in out.columns
    np.testing.assert_array_equal(out["baseline_scaled"].to_numpy(), np.zeros(5))


def test_build_features_with_baseline_in_standard_mode():
    """When baseline provided but predict_deviations=False, load_scaled stays as standard z-score."""
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0, 300.0, 400.0, 500.0]}, index=idx)
    baseline = pd.Series([200.0, 250.0, 300.0, 350.0, 400.0], index=idx, name="baseline")
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc, baseline=baseline)
    # load_scaled = (load - 300) / 100 (standard, not deviation)
    np.testing.assert_allclose(out["load_scaled"].to_numpy(), [-2, -1, 0, 1, 2])
    # baseline_scaled = (baseline - 300) / 100
    np.testing.assert_allclose(out["baseline_scaled"].to_numpy(), [-1, -0.5, 0, 0.5, 1])


def test_build_features_with_baseline_in_deviation_mode():
    """predict_deviations=True: load_scaled = (load - baseline) / load_std."""
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0, 300.0, 400.0, 500.0]}, index=idx)
    baseline = pd.Series([110.0, 190.0, 305.0, 395.0, 510.0], index=idx, name="baseline")
    sc = Scaler(stats={"load": (300.0, 100.0)})
    out = build_features(df, scaler=sc, baseline=baseline, predict_deviations=True)
    # load_scaled = (load - baseline) / 100
    expected_dev = [(100-110)/100, (200-190)/100, (300-305)/100, (400-395)/100, (500-510)/100]
    np.testing.assert_allclose(out["load_scaled"].to_numpy(), expected_dev)
    # baseline_scaled = (baseline - load_mean) / load_std
    expected_b = [(110-300)/100, (190-300)/100, (305-300)/100, (395-300)/100, (510-300)/100]
    np.testing.assert_allclose(out["baseline_scaled"].to_numpy(), expected_b)


def test_build_features_deviation_without_baseline_raises():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0, 300.0]}, index=idx)
    sc = Scaler(stats={"load": (200.0, 100.0)})
    with pytest.raises(ValueError, match="requires a baseline"):
        build_features(df, scaler=sc, predict_deviations=True)


def test_build_features_standardizes_weather():
    """Weather features come out z-scored (mean ≈ 0 on training data)."""
    from lstm_nl.data.features import fit_scaler_for_training

    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.linspace(8000, 12000, 48)}, index=idx)
    weather = pd.DataFrame(
        {c: np.linspace(0, 100, 48) for c in WEATHER_COLUMNS}, index=idx
    )
    sc = fit_scaler_for_training(df, weather=weather)
    out = build_features(df, scaler=sc, weather=weather)
    # All standardized columns should have mean near 0 and std near 1 on training data
    for col in ["load_scaled", "daylight_hours", *WEATHER_COLUMNS]:
        if col == "daylight_hours":
            continue  # daylight has low variance over 2 days; skip mean check
        assert abs(out[col].mean()) < 1e-6, f"{col} mean not ~0: {out[col].mean()}"
        assert abs(out[col].std(ddof=0) - 1.0) < 1e-6, f"{col} std not ~1: {out[col].std(ddof=0)}"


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


def test_extended_base_columns_extend_legacy():
    assert EXTENDED_BASE_FEATURE_COLUMNS[: len(BASE_FEATURE_COLUMNS)] == BASE_FEATURE_COLUMNS


def test_extended_base_adds_five_new_columns():
    new = EXTENDED_BASE_FEATURE_COLUMNS[len(BASE_FEATURE_COLUMNS):]
    assert new == ["is_weekend", "how_sin", "how_cos", "days_to_next_holiday", "is_school_holiday"]


def test_extended_full_columns_include_weather():
    assert EXTENDED_FEATURE_COLUMNS == EXTENDED_BASE_FEATURE_COLUMNS + [
        "temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m", "precipitation",
    ]


def test_days_to_next_holiday_is_standardizable():
    assert "days_to_next_holiday" in STANDARDIZABLE_COLUMNS


def test_legacy_constants_unchanged():
    # Back-compat regression test: old runs depend on these exact lists.
    assert BASE_FEATURE_COLUMNS == [
        "load_scaled", "baseline_scaled",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_holiday", "daylight_hours",
    ]
    assert FEATURE_COLUMNS[: len(BASE_FEATURE_COLUMNS)] == BASE_FEATURE_COLUMNS


# ---------------------------------------------------------------------------
# fit_scaler_for_training: extended_calendar flag
# ---------------------------------------------------------------------------

from lstm_nl.data.features import fit_scaler_for_training


def _toy_load_df(n_days: int = 60) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    # Simple load pattern with non-zero variance
    load = 10_000 + 1_000 * (idx.hour - 12)
    return pd.DataFrame({"load": load}, index=idx)


def test_fit_scaler_extended_calendar_off_omits_days_to_next_holiday():
    scaler = fit_scaler_for_training(_toy_load_df(), extended_calendar=False)
    assert "days_to_next_holiday" not in scaler.stats


def test_fit_scaler_extended_calendar_on_includes_days_to_next_holiday():
    scaler = fit_scaler_for_training(_toy_load_df(), extended_calendar=True)
    assert "days_to_next_holiday" in scaler.stats
    mean, std = scaler.stats["days_to_next_holiday"]
    assert 0.0 <= mean <= 7.0
    assert std > 0.0


def test_fit_scaler_extended_calendar_default_is_off():
    scaler = fit_scaler_for_training(_toy_load_df())
    assert "days_to_next_holiday" not in scaler.stats


# ---------------------------------------------------------------------------
# build_features: extended_calendar flag
# ---------------------------------------------------------------------------

def test_build_features_legacy_path_unchanged():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df)
    feats = build_features(df, scaler=scaler)
    assert list(feats.columns) == BASE_FEATURE_COLUMNS


def test_build_features_extended_path_appends_five_columns():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    assert list(feats.columns) == EXTENDED_BASE_FEATURE_COLUMNS


def test_build_features_extended_default_is_off():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df)
    feats = build_features(df, scaler=scaler)  # no extended_calendar arg
    assert list(feats.columns) == BASE_FEATURE_COLUMNS


def test_build_features_extended_days_to_next_holiday_is_standardized():
    # The values in the output should be z-scored (mean ~0 over training data).
    df = _toy_load_df(n_days=365)  # one year — should cover several holidays
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    col = feats["days_to_next_holiday"]
    # Mean should be near 0 (it's z-scored on this same data)
    assert abs(col.mean()) < 0.1


def test_build_features_extended_is_weekend_takes_two_values():
    df = _toy_load_df(n_days=14)
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    assert set(feats["is_weekend"].unique()) <= {0, 1}
    assert 0 in feats["is_weekend"].unique() and 1 in feats["is_weekend"].unique()


def test_build_features_extended_with_weather():
    """End-to-end shape check: extended_calendar=True + weather → 20 cols in canonical order."""
    df = _toy_load_df()
    n = len(df)
    weather = pd.DataFrame(
        {
            "temperature_2m": np.linspace(0.0, 20.0, n),
            "shortwave_radiation": np.linspace(0.0, 500.0, n),
            "cloud_cover": np.linspace(10.0, 90.0, n),
            "wind_speed_10m": np.linspace(1.0, 15.0, n),
            "precipitation": np.linspace(0.0, 5.0, n),
        },
        index=df.index,
    )
    scaler = fit_scaler_for_training(df, weather=weather, extended_calendar=True)
    feats = build_features(df, scaler=scaler, weather=weather, extended_calendar=True)
    assert list(feats.columns) == EXTENDED_FEATURE_COLUMNS
    assert len(feats) == len(df)
