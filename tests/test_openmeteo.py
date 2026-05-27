"""Tests for the Open-Meteo weather client (mocked HTTP)."""
from pathlib import Path

import pandas as pd
import pytest

from lstm_nl.data import openmeteo as om_mod


def _fake_response(start_ts: pd.Timestamp, n_hours: int) -> dict:
    """Build a fake Open-Meteo archive API response."""
    times = [(start_ts + pd.Timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(n_hours)]
    return {
        "latitude": 52.13,
        "longitude": 5.14,
        "hourly_units": {
            "temperature_2m": "°C",
            "shortwave_radiation": "W/m²",
            "cloud_cover": "%",
            "wind_speed_10m": "km/h",
            "precipitation": "mm",
        },
        "hourly": {
            "time": times,
            "temperature_2m": [10.0 + i * 0.1 for i in range(n_hours)],
            "shortwave_radiation": [0.0 if i < 6 else 200.0 for i in range(n_hours)],
            "cloud_cover": [50.0] * n_hours,
            "wind_speed_10m": [12.0] * n_hours,
            "precipitation": [0.0] * n_hours,
        },
    }


def test_initial_fetch_writes_parquet(tmp_path: Path, monkeypatch):
    response = _fake_response(pd.Timestamp("2024-01-01", tz="UTC"), 48)
    monkeypatch.setattr(om_mod, "_get", lambda url, params: response)

    cache = tmp_path / "weather.parquet"
    df = om_mod.fetch_nl_weather(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert cache.exists()
    assert len(df) == 48
    assert sorted(df.columns) == sorted(om_mod.WEATHER_COLUMNS)
    assert df.index.tz is not None
    assert str(df.index.tz) == "UTC"


def test_column_names_match_constant(tmp_path: Path, monkeypatch):
    """The DataFrame columns exactly match WEATHER_COLUMNS."""
    response = _fake_response(pd.Timestamp("2024-01-01", tz="UTC"), 24)
    monkeypatch.setattr(om_mod, "_get", lambda url, params: response)

    df = om_mod.fetch_nl_weather(
        cache_path=tmp_path / "w.parquet",
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-02", tz="UTC"),
    )
    # All 5 weather columns present
    for col in om_mod.WEATHER_COLUMNS:
        assert col in df.columns


def test_incremental_fetch_appends(tmp_path: Path, monkeypatch):
    cache = tmp_path / "w.parquet"
    existing_idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    existing = pd.DataFrame(
        {col: [1.0, 2.0, 3.0] for col in om_mod.WEATHER_COLUMNS},
        index=existing_idx,
    )
    existing.to_parquet(cache)

    response = _fake_response(pd.Timestamp("2024-01-01 03:00", tz="UTC"), 24)
    calls = []
    monkeypatch.setattr(om_mod, "_get", lambda url, params: (calls.append(params) or response))

    df = om_mod.fetch_nl_weather(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert len(df) == 27  # 3 cached + 24 fetched
    assert len(calls) == 1
    # Should request from day where cache ended
    assert calls[0]["start_date"] == "2024-01-01"
    assert calls[0]["end_date"] == "2024-01-03"


def test_skip_fetch_if_cache_already_complete(tmp_path: Path, monkeypatch):
    cache = tmp_path / "w.parquet"
    existing_idx = pd.date_range("2024-01-01 20:00", periods=4, freq="h", tz="UTC")
    existing = pd.DataFrame(
        {col: [1.0] * 4 for col in om_mod.WEATHER_COLUMNS},
        index=existing_idx,
    )
    existing.to_parquet(cache)

    calls = []
    monkeypatch.setattr(om_mod, "_get", lambda u, p: calls.append((u, p)))

    df = om_mod.fetch_nl_weather(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 23:00", tz="UTC"),
    )
    assert len(calls) == 0
    assert len(df) == 4


def test_load_cache_missing_returns_none(tmp_path: Path):
    assert om_mod.load_cache(tmp_path / "nope.parquet") is None


def test_parse_response_misaligned_arrays_raises():
    payload = {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [10.0, 11.0],
            "shortwave_radiation": [0.0],  # WRONG length
            "cloud_cover": [50.0, 50.0],
            "wind_speed_10m": [12.0, 12.0],
            "precipitation": [0.0, 0.0],
        },
    }
    with pytest.raises(ValueError, match="misaligned"):
        om_mod._parse_response(payload)


def test_parse_response_missing_column_raises():
    payload = {
        "hourly": {
            "time": ["2024-01-01T00:00"],
            "temperature_2m": [10.0],
            # missing shortwave_radiation, cloud_cover, wind_speed_10m, precipitation
        },
    }
    with pytest.raises(ValueError, match="missing"):
        om_mod._parse_response(payload)
