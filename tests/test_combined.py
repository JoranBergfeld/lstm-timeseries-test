"""Tests for the multi-source combined fetcher."""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from lstm_nl.data import combined as combined_mod


def _hourly_raw(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    """A canonical hourly DataFrame in UTC with a 'load' column."""
    idx = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"load": values}, index=idx, dtype=float)


def test_combined_energycharts_only_no_token(tmp_path: Path, monkeypatch):
    """Without an ENTSO-E token, only Energy-Charts is used."""
    ec_df = _hourly_raw([10.0, 20.0, 30.0])

    monkeypatch.setattr(combined_mod, "_fetch_energycharts", lambda **kw: ec_df)
    # ENTSO-E fetcher should not be called when token is None
    monkeypatch.setattr(
        combined_mod, "_fetch_entsoe",
        lambda **kw: pytest.fail("ENTSO-E fetcher should not be called when no token"),
    )

    df, stats = combined_mod.fetch_combined_load(
        entsoe_token=None,
        cache_dir=tmp_path,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 03:00", tz="UTC"),
    )
    assert len(df) == 3
    assert "entsoe" not in stats.rows_per_source
    assert stats.rows_per_source["energycharts"] == 3


def test_combined_both_sources_present(tmp_path: Path, monkeypatch):
    """When both sources have data, energycharts wins on overlap, entsoe fills gaps."""
    ec_df = _hourly_raw([10.0, 20.0, 30.0])  # 00, 01, 02
    en_df = _hourly_raw([10.0, 20.0, 30.0, 40.0], start="2024-01-01")  # 00..03

    monkeypatch.setattr(combined_mod, "_fetch_energycharts", lambda **kw: ec_df)
    monkeypatch.setattr(combined_mod, "_fetch_entsoe", lambda **kw: en_df)

    df, stats = combined_mod.fetch_combined_load(
        entsoe_token="dummy",
        cache_dir=tmp_path,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 04:00", tz="UTC"),
    )
    assert len(df) == 4
    # Energycharts wins for 00..02; entsoe fills 03
    assert df["load"].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert stats.rows_per_source == {"energycharts": 3, "entsoe": 4}
    assert stats.overlap == 3
    assert stats.disagreements == 0  # they agree on the overlap


def test_combined_disagreement_logged(tmp_path: Path, monkeypatch):
    """When sources disagree on a timestamp, the count is recorded."""
    ec_df = _hourly_raw([10.0, 20.0, 30.0])
    en_df = _hourly_raw([11.0, 20.0, 35.0])  # differ at idx 0 and 2

    monkeypatch.setattr(combined_mod, "_fetch_energycharts", lambda **kw: ec_df)
    monkeypatch.setattr(combined_mod, "_fetch_entsoe", lambda **kw: en_df)

    df, stats = combined_mod.fetch_combined_load(
        entsoe_token="dummy",
        cache_dir=tmp_path,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 03:00", tz="UTC"),
    )
    assert df["load"].tolist() == [10.0, 20.0, 30.0]  # energycharts wins
    assert stats.disagreements == 2


def test_combined_writes_canonical_parquet(tmp_path: Path, monkeypatch):
    """The combined output is saved to cache_dir/combined_nl_load.parquet."""
    ec_df = _hourly_raw([10.0, 20.0])
    monkeypatch.setattr(combined_mod, "_fetch_energycharts", lambda **kw: ec_df)

    df, stats = combined_mod.fetch_combined_load(
        entsoe_token=None,
        cache_dir=tmp_path,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 02:00", tz="UTC"),
    )
    combined_path = tmp_path / "combined_nl_load.parquet"
    assert combined_path.exists()
    saved = pd.read_parquet(combined_path)
    assert len(saved) == 2
    assert saved.columns.tolist() == ["load"]


def test_combined_entsoe_failure_falls_back_to_energycharts(tmp_path: Path, monkeypatch):
    """If ENTSO-E fetch raises, we log and continue with Energy-Charts data."""
    ec_df = _hourly_raw([10.0, 20.0])

    def boom(**kw):
        raise RuntimeError("entsoe API error")

    monkeypatch.setattr(combined_mod, "_fetch_energycharts", lambda **kw: ec_df)
    monkeypatch.setattr(combined_mod, "_fetch_entsoe", boom)

    df, stats = combined_mod.fetch_combined_load(
        entsoe_token="dummy",
        cache_dir=tmp_path,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-01 02:00", tz="UTC"),
    )
    assert len(df) == 2
    assert "entsoe" not in stats.rows_per_source
