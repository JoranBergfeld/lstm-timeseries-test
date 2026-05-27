"""Multi-source combined load fetcher.

Pulls from Energy-Charts (always, no auth) and ENTSO-E (if token provided),
normalizes both to the canonical format, combines them with Energy-Charts
as the primary source, and writes the result to a single Parquet file.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .preprocess import CombineStats, combine_load_sources, normalize_load_df

log = logging.getLogger(__name__)

COMBINED_FILENAME = "combined_nl_load.parquet"
ENERGYCHARTS_FILENAME = "energycharts_nl_load.parquet"
ENTSOE_FILENAME = "entsoe_nl_load.parquet"


def _fetch_energycharts(*, cache_path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Indirection for testability — delegates to the energycharts module."""
    from . import energycharts
    return energycharts.fetch_nl_load(cache_path=cache_path, start=start, end=end)


def _fetch_entsoe(*, token: str, cache_path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Indirection for testability — delegates to the entsoe module."""
    from . import entsoe
    return entsoe.fetch_nl_load(token=token, cache_path=cache_path, start=start, end=end)


def fetch_combined_load(
    *,
    entsoe_token: Optional[str],
    cache_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, CombineStats]:
    """Fetch NL load from Energy-Charts (always) and ENTSO-E (if token), combine, cache.

    Args:
        entsoe_token: ENTSO-E API token, or None to skip ENTSO-E entirely.
        cache_dir: Directory where per-source and combined Parquet caches are written.
        start, end: UTC tz-aware Timestamps (inclusive start, exclusive end).

    Returns:
        (combined_df, stats) where combined_df is canonical (UTC, hourly, 'load' column)
        and stats reports per-source row counts plus overlap/disagreement info.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_dfs: list[pd.DataFrame] = []
    names: list[str] = []

    # 1. Energy-Charts (always; works without auth)
    try:
        ec_raw = _fetch_energycharts(
            cache_path=cache_dir / ENERGYCHARTS_FILENAME,
            start=start,
            end=end,
        )
        raw_dfs.append(normalize_load_df(ec_raw))
        names.append("energycharts")
    except Exception as e:  # noqa: BLE001
        log.warning("Energy-Charts fetch failed: %s", e)

    # 2. ENTSO-E (only if token provided; on failure, continue without)
    if entsoe_token:
        try:
            en_raw = _fetch_entsoe(
                token=entsoe_token,
                cache_path=cache_dir / ENTSOE_FILENAME,
                start=start,
                end=end,
            )
            raw_dfs.append(normalize_load_df(en_raw))
            names.append("entsoe")
        except Exception as e:  # noqa: BLE001
            log.warning("ENTSO-E fetch failed (continuing without): %s", e)

    if not raw_dfs:
        raise RuntimeError("No data sources succeeded — both Energy-Charts and ENTSO-E failed")

    combined, stats = combine_load_sources(raw_dfs, names=names)
    combined.to_parquet(cache_dir / COMBINED_FILENAME)
    return combined, stats
