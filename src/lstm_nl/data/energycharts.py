"""Energy-Charts API client for NL total load.

Wraps the public, no-auth REST API at https://api.energy-charts.info
Endpoint: GET /load?country=nl&start=YYYY-MM-DD&end=YYYY-MM-DD

Returns hourly NL load (MW). Cached as Parquet with incremental fetch.

This module returns 'raw' DataFrames — pass them through
lstm_nl.data.preprocess.normalize_load_df for the canonical format.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

BASE_URL = "https://api.energy-charts.info"
COUNTRY_NL = "nl"


def _get(url: str, params: dict) -> dict:
    """HTTP GET helper. Isolated so tests can monkeypatch without hitting the network."""
    import urllib.parse
    import urllib.request
    import json

    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"User-Agent": "lstm-nl/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_cache(cache_path: str | Path) -> Optional[pd.DataFrame]:
    """Return cached Energy-Charts DataFrame, or None if no cache exists."""
    p = Path(cache_path)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _parse_response(payload: dict) -> pd.DataFrame:
    """Convert an Energy-Charts /load JSON response to a DataFrame."""
    unix_secs = payload.get("unix_seconds", [])
    loads = payload.get("load", [])
    if len(unix_secs) != len(loads):
        raise ValueError(
            f"Energy-Charts response has misaligned arrays: "
            f"{len(unix_secs)} timestamps vs {len(loads)} load values"
        )
    if not unix_secs:
        return pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC", name=None))
    idx = pd.to_datetime(unix_secs, unit="s", utc=True)
    return pd.DataFrame({"load": loads}, index=idx, dtype=float)


def fetch_nl_load(
    *,
    cache_path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch NL total load from Energy-Charts for [start, end), appending to cache.

    - If no cache: fetch [start, end).
    - If cache exists and covers [start, end): no API call.
    - Otherwise: fetch only timestamps after last cached one.
    Returns the merged DataFrame ('raw' format — pass through normalize_load_df).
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

    params = {
        "country": COUNTRY_NL,
        "start": fetch_start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
    }
    payload = _get(f"{BASE_URL}/load", params)
    new = _parse_response(payload)

    if new.empty and existing is not None:
        return existing

    if existing is not None and not existing.empty:
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = new.sort_index()

    combined.to_parquet(cache_path)
    return combined
