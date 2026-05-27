"""Tests for the ENTSO-E client wrapper (mocked underlying API)."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from lstm_nl.data import entsoe as entsoe_mod


def _fake_series(start: str, periods: int) -> pd.Series:
    idx = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    return pd.Series(range(periods), index=idx, dtype=float, name="Actual Load")


def test_initial_fetch_writes_parquet(tmp_path: Path, monkeypatch):
    fake_client = MagicMock()
    fake_client.query_load.return_value = _fake_series("2024-01-01", 48)
    monkeypatch.setattr(entsoe_mod, "_build_client", lambda token: fake_client)

    cache = tmp_path / "load.parquet"
    df = entsoe_mod.fetch_nl_load(
        token="dummy",
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert cache.exists()
    assert len(df) == 48
    assert df.columns.tolist() == ["load"]
    assert df.index.tz is not None


def test_incremental_fetch_appends(tmp_path: Path, monkeypatch):
    cache = tmp_path / "load.parquet"
    # Seed cache with day 1
    existing = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    existing.to_parquet(cache)

    # Only day 2 should be fetched
    fake_client = MagicMock()
    fake_client.query_load.return_value = _fake_series("2024-01-02", 24)
    monkeypatch.setattr(entsoe_mod, "_build_client", lambda token: fake_client)

    df = entsoe_mod.fetch_nl_load(
        token="dummy",
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    # 3 existing + 24 fetched
    assert len(df) == 27
    # query_load called with start at day 2 (after last cached timestamp)
    called_start = fake_client.query_load.call_args.kwargs.get("start") or fake_client.query_load.call_args.args[1]
    assert called_start == pd.Timestamp("2024-01-01 03:00", tz="UTC")


def test_load_cache_only(tmp_path: Path):
    cache = tmp_path / "load.parquet"
    df_in = pd.DataFrame(
        {"load": [1.0, 2.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
    )
    df_in.to_parquet(cache)
    out = entsoe_mod.load_cache(cache)
    assert list(out["load"]) == [1.0, 2.0]
    assert out.index.tz is not None


def test_load_cache_missing_returns_none(tmp_path: Path):
    assert entsoe_mod.load_cache(tmp_path / "nope.parquet") is None


def test_fetch_handles_dataframe_return_type(tmp_path: Path, monkeypatch):
    """Modern entsoe-py returns a single-column DataFrame, not a Series."""
    idx = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
    fake_df = pd.DataFrame({"Actual Load": range(24)}, index=idx, dtype=float)

    fake_client = MagicMock()
    fake_client.query_load.return_value = fake_df
    monkeypatch.setattr(entsoe_mod, "_build_client", lambda token: fake_client)

    cache = tmp_path / "load.parquet"
    df = entsoe_mod.fetch_nl_load(
        token="dummy",
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-02", tz="UTC"),
    )
    assert df.columns.tolist() == ["load"]
    assert len(df) == 24
    assert df["load"].iloc[0] == 0.0
