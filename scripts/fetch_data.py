"""Initial backfill + incremental update of NL hourly load from ENTSO-E.

Usage:
    python scripts/fetch_data.py
    python scripts/fetch_data.py --start 2015-01-01

Reads ENTSOE_API_TOKEN from environment (or .env).
Writes data/raw/entsoe_nl_load.parquet (created/appended).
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

from lstm_nl.data.entsoe import fetch_nl_load  # noqa: E402

DEFAULT_CACHE = Path("data/raw/entsoe_nl_load.parquet")
DEFAULT_START = "2015-01-01"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START, help="ISO date, default 2015-01-01")
    parser.add_argument(
        "--end",
        default=None,
        help="ISO date (exclusive). Default: now, rounded down to the hour.",
    )
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = parser.parse_args()

    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        print("ERROR: ENTSOE_API_TOKEN not set (see .env.example).", file=sys.stderr)
        return 2

    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.utcnow().floor("h")

    print(f"Fetching NL load from {start} to {end} ...")
    df = fetch_nl_load(token=token, cache_path=args.cache, start=start, end=end)
    print(f"Cache now has {len(df):,} rows: {df.index.min()} → {df.index.max()}")
    print(f"NaN count: {int(df['load'].isna().sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
