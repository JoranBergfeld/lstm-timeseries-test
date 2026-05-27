"""Energy-Charts API client for NL total load.

Wraps the public, no-auth REST API at https://api.energy-charts.info
Endpoint: GET /public_power?country=nl&start=YYYY-MM-DD&end=YYYY-MM-DD

Returns NL load (MW) extracted from the 'Load' entry in production_types.
Resolution is 15-min for recent data and hourly for older data (2015).
Cached as Parquet with incremental fetch.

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
    """Convert an Energy-Charts /public_power JSON response to a DataFrame.

    The Load series is one of several entries in `production_types` (alongside
    Nuclear, Wind, Solar, etc.). We extract it by name.
    """
    unix_secs = payload.get("unix_seconds", [])
    production_types = payload.get("production_types", [])

    load_data = None
    for pt in production_types:
        if pt.get("name") == "Load":
            load_data = pt.get("data", [])
            break

    if load_data is None:
        # Empty response (no rows) is OK; missing 'Load' series entirely is an error.
        if not unix_secs:
            return pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC", name=None))
        raise ValueError("Energy-Charts /public_power response has no 'Load' production_type")

    if len(unix_secs) != len(load_data):
        raise ValueError(
            f"Energy-Charts response has misaligned arrays: "
            f"{len(unix_secs)} timestamps vs {len(load_data)} load values"
        )
    if not unix_secs:
        return pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC", name=None))
    idx = pd.to_datetime(unix_secs, unit="s", utc=True)
    return pd.DataFrame({"load": load_data}, index=idx, dtype=float)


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
    payload = _get(f"{BASE_URL}/public_power", params)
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
