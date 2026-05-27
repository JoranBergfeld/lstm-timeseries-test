"""Produce a 24h forecast for tomorrow from a trained run.

Usage:
    python scripts/forecast.py --run runs/2026-05-27_14-30-12__baseline
    python scripts/forecast.py --run runs/<dir> --out forecast.json
    python scripts/forecast.py --run runs/<dir> --no-refresh
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.data.combined import COMBINED_FILENAME, fetch_combined_load  # noqa: E402
from lstm_nl.data.preprocess import normalize_load_df  # noqa: E402
from lstm_nl.eval.forecast import (  # noqa: E402
    forecast_next_window,
    forecast_to_json,
    load_run,
)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Path to a runs/<dir>")
    parser.add_argument(
        "--cache-dir",
        default="data/raw",
        help="Directory holding the cached source Parquets (default data/raw)",
    )
    parser.add_argument("--out", default=None, help="If set, write JSON here; else print to stdout")
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Skip fetching fresh data; use whatever is in the combined cache",
    )
    args = parser.parse_args()

    cfg, scaler, model = load_run(args.run)
    cache_dir = Path(args.cache_dir)
    combined_path = cache_dir / COMBINED_FILENAME

    if args.no_refresh:
        if not combined_path.exists():
            print(
                f"ERROR: --no-refresh set but {combined_path} doesn't exist. "
                f"Run scripts/fetch_data.py first.",
                file=sys.stderr,
            )
            return 2
        df = pd.read_parquet(combined_path)
        df = normalize_load_df(df)
    else:
        token = os.environ.get("ENTSOE_API_TOKEN")
        df, stats = fetch_combined_load(
            entsoe_token=token,
            cache_dir=cache_dir,
            start=pd.Timestamp("2015-01-01", tz="UTC"),
            end=pd.Timestamp.utcnow().floor("h"),
        )
        print(
            f"Refreshed combined cache: {len(df):,} rows, "
            f"sources={dict(stats.rows_per_source)}, "
            f"disagreements={stats.disagreements}",
            file=sys.stderr,
        )

    f = forecast_next_window(cfg=cfg, scaler=scaler, model=model, recent_load=df)
    js = forecast_to_json(f)
    if args.out:
        Path(args.out).write_text(js)
        print(f"Wrote {args.out}")
    else:
        print(js)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
