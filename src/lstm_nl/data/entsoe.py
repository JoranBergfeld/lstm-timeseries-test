"""ENTSO-E Transparency Platform client for NL total load.

We wrap `entsoe-py` so the rest of the codebase can ignore its quirks
(e.g. tz handling, Series-vs-DataFrame return types).

Cached as Parquet at `data/raw/entsoe_nl_load.parquet`. Subsequent
fetches only request the missing tail of the series.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

NL_BIDDING_ZONE = "NL"


def _build_client(token: str):
    """Construct an entsoe-py client. Isolated so tests can monkeypatch."""
    from entsoe import EntsoePandasClient  # imported lazily

    return EntsoePandasClient(api_key=token)


def load_cache(cache_path: str | Path) -> Optional[pd.DataFrame]:
    """Return cached load DataFrame, or None if no cache exists."""
    p = Path(cache_path)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _query(client, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Call entsoe-py and normalize its return value to a DataFrame with one 'load' column.

    Current entsoe-py returns a DataFrame for query_load. Older versions returned a
    Series — we handle both for compatibility.
    """
    result = client.query_load(country_code=NL_BIDDING_ZONE, start=start, end=end)
    if isinstance(result, pd.Series):
        df = result.to_frame(name="load")
    else:
        df = result.copy()
        # Take the first column whatever it's named, rename to 'load'
        df.columns = ["load"] + list(df.columns[1:])
        df = df[["load"]]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df


def fetch_nl_load(
    *,
    token: str,
    cache_path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch NL total load from ENTSO-E for [start, end), appending to cache.

    - If no cache exists: fetch the full [start, end) range.
    - If cache exists: fetch only timestamps after the last cached one.
    Returns the merged DataFrame.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_cache(cache_path)
    if existing is not None and not existing.empty:
        fetch_start = existing.index.max() + pd.Timedelta(hours=1)
        if fetch_start >= end:
            return existing
    else:
        fetch_start = start

    client = _build_client(token)
    new = _query(client, start=fetch_start, end=end)

    if existing is not None and not existing.empty:
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = new.sort_index()

    combined.to_parquet(cache_path)
    return combined
