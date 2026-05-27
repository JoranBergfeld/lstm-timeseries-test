"""Open-Meteo weather client for NL hourly weather data.

Public, no-auth REST API at https://archive-api.open-meteo.com (historical) and
https://api.open-meteo.com (forecast). We use the archive endpoint for training
data; the forecast endpoint is referenced by name only — production-time
inference would point at it via a small flag in the same fetcher.

Coordinates default to De Bilt area (52.1, 5.18), the canonical NL reference
station. Open-Meteo auto-snaps to the nearest grid cell (~52.13, ~5.14).

Returns 'raw' DataFrames — pass through lstm_nl.data.preprocess.normalize_load_df
if you want canonical (UTC, hourly, deduped, sorted) — though weather data from
this source is already in that shape.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# De Bilt area — central NL, the KNMI reference station coordinates.
DEFAULT_LAT = 52.1
DEFAULT_LON = 5.18

# Weather columns we request. Order is the canonical order for downstream code.
WEATHER_COLUMNS: list[str] = [
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]


def _get(url: str, params: dict) -> dict:
    """HTTP GET helper. Isolated so tests can monkeypatch without network calls."""
    import json
    import urllib.parse
    import urllib.request

    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"User-Agent": "lstm-nl/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_cache(cache_path: str | Path) -> Optional[pd.DataFrame]:
    """Return cached weather DataFrame, or None if no cache exists."""
    p = Path(cache_path)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _parse_response(payload: dict) -> pd.DataFrame:
    """Convert an Open-Meteo archive/forecast JSON response to a DataFrame."""
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])

    if not times:
        return pd.DataFrame(
            {c: [] for c in WEATHER_COLUMNS},
            index=pd.DatetimeIndex([], tz="UTC"),
        )

    missing = [c for c in WEATHER_COLUMNS if c not in hourly]
    if missing:
        raise ValueError(f"Open-Meteo response missing required columns: {missing}")

    n = len(times)
    for col in WEATHER_COLUMNS:
        if len(hourly[col]) != n:
            raise ValueError(
                f"Open-Meteo response has misaligned arrays: "
                f"{col} length {len(hourly[col])} vs time length {n}"
            )

    idx = pd.to_datetime(times, utc=True)
    return pd.DataFrame({c: hourly[c] for c in WEATHER_COLUMNS}, index=idx, dtype=float)


def fetch_nl_weather(
    *,
    cache_path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
) -> pd.DataFrame:
    """Fetch NL weather for [start, end), appending to cache.

    Same incremental semantics as the load fetchers:
    - No cache: fetch full [start, end).
    - Cache covers range: no API call.
    - Otherwise: fetch only the tail after the last cached hour.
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
        "latitude": lat,
        "longitude": lon,
        "start_date": fetch_start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(WEATHER_COLUMNS),
        "timezone": "UTC",
    }
    payload = _get(ARCHIVE_URL, params)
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
