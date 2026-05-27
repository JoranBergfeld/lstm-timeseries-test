"""Fetch NL hourly load data from one or more sources.

Default behavior is to combine Energy-Charts (no auth) and ENTSO-E (if
ENTSOE_API_TOKEN is set), producing a single canonical Parquet file at
data/raw/combined_nl_load.parquet that the training pipeline reads.

Usage:
    python scripts/fetch_data.py                           # combined (default)
    python scripts/fetch_data.py --source energycharts     # EC only, no token needed
    python scripts/fetch_data.py --source entsoe           # ENTSO-E only (needs token)
    python scripts/fetch_data.py --start 2015-01-01        # specify backfill start
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Make src/ importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.data.combined import (  # noqa: E402
    COMBINED_FILENAME,
    ENERGYCHARTS_FILENAME,
    ENTSOE_FILENAME,
    fetch_combined_load,
)
from lstm_nl.data.energycharts import fetch_nl_load as fetch_ec  # noqa: E402
from lstm_nl.data.entsoe import fetch_nl_load as fetch_entsoe  # noqa: E402
from lstm_nl.data.openmeteo import fetch_nl_weather  # noqa: E402
from lstm_nl.data.preprocess import normalize_load_df  # noqa: E402

WEATHER_FILENAME = "openmeteo_nl_weather.parquet"

DEFAULT_CACHE_DIR = Path("data/raw")
DEFAULT_START = "2015-01-01"
SOURCES = ("combined", "energycharts", "entsoe")


def _print_summary(df: pd.DataFrame, label: str) -> None:
    print(f"\n--- {label} ---")
    print(f"  Rows:       {len(df):,}")
    if len(df) > 0:
        print(f"  Range:      {df.index.min()} → {df.index.max()}")
        nans = int(df["load"].isna().sum())
        print(f"  NaN count:  {nans:,}")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default="combined",
        help="Which data source to fetch (default: combined)",
    )
    parser.add_argument("--start", default=DEFAULT_START, help="ISO date, default 2015-01-01")
    parser.add_argument(
        "--end",
        default=None,
        help="ISO date (exclusive). Default: now, rounded down to the hour.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help=f"Output directory (default {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--with-weather",
        action="store_true",
        help="Also fetch hourly weather from Open-Meteo (writes openmeteo_nl_weather.parquet).",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.utcnow().floor("h")
    token = os.environ.get("ENTSOE_API_TOKEN")

    # Fail-fast token check before any network I/O
    if args.source == "entsoe" and not token:
        print("ERROR: --source entsoe requires ENTSOE_API_TOKEN (see .env.example).", file=sys.stderr)
        return 2

    print(f"Fetching NL load: source={args.source}, range={start} → {end}")

    if args.source == "combined":
        df, stats = fetch_combined_load(
            entsoe_token=token,
            cache_dir=cache_dir,
            start=start,
            end=end,
        )
        print("\n--- Combined sources ---")
        for name, n in stats.rows_per_source.items():
            print(f"  {name:<14} {n:,} rows")
        print(f"  overlap:       {stats.overlap:,} timestamps")
        print(f"  disagreements: {stats.disagreements:,} (sources differ on the same timestamp)")
        _print_summary(df, f"Output → {cache_dir / COMBINED_FILENAME}")

    elif args.source == "energycharts":
        raw = fetch_ec(
            cache_path=cache_dir / ENERGYCHARTS_FILENAME,
            start=start,
            end=end,
        )
        df = normalize_load_df(raw)
        _print_summary(df, f"Output → {cache_dir / ENERGYCHARTS_FILENAME}")

    elif args.source == "entsoe":
        raw = fetch_entsoe(
            token=token,
            cache_path=cache_dir / ENTSOE_FILENAME,
            start=start,
            end=end,
        )
        df = normalize_load_df(raw)
        _print_summary(df, f"Output → {cache_dir / ENTSOE_FILENAME}")

    if args.with_weather:
        print(f"\nFetching NL weather: range={start} → {end}")
        wdf = fetch_nl_weather(cache_path=cache_dir / WEATHER_FILENAME, start=start, end=end)
        print(f"--- Weather → {cache_dir / WEATHER_FILENAME} ---")
        print(f"  Rows:    {len(wdf):,}")
        if len(wdf) > 0:
            print(f"  Range:   {wdf.index.min()} → {wdf.index.max()}")
            print(f"  Columns: {list(wdf.columns)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
