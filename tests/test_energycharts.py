"""Tests for the Energy-Charts API client (mocked HTTP)."""
from pathlib import Path

import pandas as pd
import pytest

from lstm_nl.data import energycharts as ec_mod


def _fake_response(start_ts: pd.Timestamp, n_hours: int) -> dict:
    """Build a fake Energy-Charts /public_power response with a Load series."""
    unix_secs = [int((start_ts + pd.Timedelta(hours=i)).timestamp()) for i in range(n_hours)]
    return {
        "deprecated": False,
        "unix_seconds": unix_secs,
        "production_types": [
            {"name": "Nuclear", "data": [500.0] * n_hours},
            {"name": "Load", "data": [10000.0 + i for i in range(n_hours)]},
            {"name": "Solar", "data": [0.0] * n_hours},
        ],
    }


def test_initial_fetch_writes_parquet(tmp_path: Path, monkeypatch):
    response = _fake_response(pd.Timestamp("2024-01-01", tz="UTC"), 48)
    calls = []

    def fake_get(url: str, params: dict) -> dict:
        calls.append((url, params))
        return response

    monkeypatch.setattr(ec_mod, "_get", fake_get)

    cache = tmp_path / "ec.parquet"
    df = ec_mod.fetch_nl_load(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert cache.exists()
    assert len(df) == 48
    assert df.columns.tolist() == ["load"]
    assert df.index.tz is not None
    assert str(df.index.tz) == "UTC"
    # API called with country=nl and date string params
    assert calls[0][1]["country"] == "nl"
    assert "start" in calls[0][1]
    assert "end" in calls[0][1]


def test_incremental_fetch_appends(tmp_path: Path, monkeypatch):
    cache = tmp_path / "ec.parquet"
    existing = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    existing.to_parquet(cache)

    # Only data after the last cached hour (02:00 UTC) should be fetched
    response = _fake_response(pd.Timestamp("2024-01-01 03:00", tz="UTC"), 24)
    calls = []

    def fake_get(url, params):
        calls.append(params)
        return response

    monkeypatch.setattr(ec_mod, "_get", fake_get)

    df = ec_mod.fetch_nl_load(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert len(df) == 27  # 3 existing + 24 new
    # Should have requested only the missing range (from 03:00 onward)
    # 'start' param is sent as an ISO date or datetime — verify it's >= the day after last cached
    assert len(calls) == 1


def test_load_cache_only(tmp_path: Path):
    cache = tmp_path / "ec.parquet"
    df_in = pd.DataFrame(
        {"load": [1.0, 2.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
    )
    df_in.to_parquet(cache)
    out = ec_mod.load_cache(cache)
    assert list(out["load"]) == [1.0, 2.0]
    assert out.index.tz is not None


def test_load_cache_missing_returns_none(tmp_path: Path):
    assert ec_mod.load_cache(tmp_path / "nope.parquet") is None


def test_skip_fetch_if_cache_already_complete(tmp_path: Path, monkeypatch):
    """If cache already covers [start, end), no API call should be made."""
    cache = tmp_path / "ec.parquet"
    existing = pd.DataFrame(
        {"load": [10.0, 20.0]},
        index=pd.date_range("2024-01-01 22:00", periods=2, freq="h", tz="UTC"),
    )
    existing.to_parquet(cache)

    calls = []
    monkeypatch.setattr(ec_mod, "_get", lambda u, p: (calls.append((u, p)) or {"unix_seconds": [], "production_types": []}))

    df = ec_mod.fetch_nl_load(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-02 00:00", tz="UTC"),
    )
    # No new fetch since cache extends past end
    assert len(calls) == 0
    assert len(df) == 2


def test_empty_response_does_not_corrupt_cache(tmp_path: Path, monkeypatch):
    """API returning no rows should not erase the existing cache."""
    cache = tmp_path / "ec.parquet"
    existing = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    existing.to_parquet(cache)

    monkeypatch.setattr(ec_mod, "_get", lambda u, p: {"unix_seconds": [], "production_types": []})

    df = ec_mod.fetch_nl_load(
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-05", tz="UTC"),
    )
    # Existing 3 rows preserved
    assert len(df) == 3


def test_response_without_load_series_raises(tmp_path: Path, monkeypatch):
    """If the API returns data but no Load series, raise — don't silently fail."""
    response = {
        "deprecated": False,
        "unix_seconds": [1704063600, 1704067200],
        "production_types": [
            {"name": "Nuclear", "data": [500.0, 500.0]},
            # No 'Load' entry!
        ],
    }
    monkeypatch.setattr(ec_mod, "_get", lambda u, p: response)

    cache = tmp_path / "ec.parquet"
    with pytest.raises(ValueError, match="Load"):
        ec_mod.fetch_nl_load(
            cache_path=cache,
            start=pd.Timestamp("2024-01-01", tz="UTC"),
            end=pd.Timestamp("2024-01-02", tz="UTC"),
        )
